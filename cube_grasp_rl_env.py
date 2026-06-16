"""柔性物体抓取RL训练环境

支持四种训练模式：
1. 纯夹取训练 (grasp_only=True)
2. 夹取+抬起训练 (grasp_only=False)
3. 柔性纯夹取 (flexible_grasp_only=True)
4. 柔性抓取+抬起 (flexible_grasp_lift=True)

状态空间 (20维)：触觉 + 夹爪状态 + 力矩 + 触觉差分
动作空间：力矩增量 [-1, 1]
"""

import numpy as np
import mujoco
import mujoco.viewer
import gymnasium as gym
from gymnasium import spaces
import os

from soft_cube import SoftCube
from tactile_sensor import TactileSensor
from ik_solver import IKSolver
from grasp_controller import GraspController


class CubeGraspRLEnv(gym.Env):
    """柔性物体抓取强化学习环境

    四种训练模式：
        1. grasp_only=True: 纯夹取，稳定夹持1s且形变<阈值
        2. grasp_only=False: 夹取+抬起10cm，测试稳定性
        3. flexible_grasp_only=True: 柔性纯夹取，物体参数随机化
        4. flexible_grasp_lift=True: 柔性抓取+抬起，全流程随机化

    状态空间 (20维) - 仅依赖夹爪传感器:
        - 触觉信息 (10): 左右手指各5个传感器点法向力
        - 夹爪状态 (2): 手指间距 + 当前位置
        - 当前力矩 (2): 左右手指力矩
        - 触觉差分 (10): 前后帧触觉值变化率（捕获形变动态）

    动作空间 (1维):
        - 力矩增量 [-1, 1]，叠加到当前力矩
        - 安全力矩限制由最软物体设定

    奖励函数:
        - 接触力进入目标窗口 +reward
        - 指间距变化 > 形变阈值 -penalty
        - 滑移检测（触觉方差大/指间距突增） -penalty
        - 物体提升高度超过目标 +success_bonus
        - 力矩变化率惩罚，保证平滑
    """

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 50}

    # 机械臂关节名称
    JOINT_NAMES = [f"fr3v2_joint{i}" for i in range(1, 8)]

    # 初始关节角度 (home position)
    HOME_JOINT_ANGLES = np.array([0, 0, 0, -1.57079, 0, 1.57079, 0])

    # 立方体初始位置
    CUBE_INIT_POS = np.array([0.6, 0.0, 0.02])

    # 抓取位置高度偏移（立方体上方 5mm）
    GRASP_HEIGHT_OFFSET = 0.005

    # 抬起高度
    LIFT_HEIGHT = 0.10  # 10cm

    # 目标接触力窗口 (N)
    TARGET_FORCE_MIN = 3.0  # 降低最小力阈值
    TARGET_FORCE_MAX = 50.0  # 提高最大力阈值

    # 形变阈值 (m)
    DEFORMATION_THRESHOLD = 0.008  # 8mm，放宽形变阈值

    # 滑移检测阈值（更敏感）
    SLIP_FORCE_VARIANCE_THRESHOLD = 30.0  # 降低阈值，更敏感
    SLIP_GAP_CHANGE_THRESHOLD = 0.002  # 2mm，更敏感

    # 安全力矩限制 (N·m)
    MAX_SAFE_TORQUE = 60.0  # 提高力矩限制

    def __init__(self, render_mode='human', max_steps=500,
                 grasp_only=True, flexible=False, verbose=True):
        """初始化环境

        Parameters
        ----------
        render_mode : str
            渲染模式
        max_steps : int
            最大步数
        grasp_only : bool
            True: 只训练夹取，不抬起
            False: 夹取成功后自动抬起
        flexible : bool
            True: 启用柔性物体模式（参数随机化、形变约束、滑移检测）
            False: 刚性物体模式
        verbose : bool
            是否打印详细信息
        """
        super().__init__()

        self.render_mode = render_mode
        self.max_steps = max_steps
        self.grasp_only = grasp_only
        self.flexible = flexible
        self.verbose = verbose

        # 加载模型
        xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # 初始化模块
        self.soft_cube = SoftCube(self.model, self.data)
        self.tactile_sensor = TactileSensor(self.model, self.data)
        self.ik_solver = IKSolver(self.model, self.data)
        self.grasp_controller = GraspController(self.model, self.data)

        # 可视化相关
        self._viewer = None
        self._viewer_running = False

        # 机械臂执行器 ID
        self._arm_act_ids = []
        for name in self.JOINT_NAMES:
            act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            self._arm_act_ids.append(act_id)

        # 夹爪执行器 ID
        self._finger_act1_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator1"
        )

        # 立方体关节 ID
        self._cube_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free'
        )
        self._cube_qpos_addr = self.model.jnt_qposadr[self._cube_joint_id]

        # 定义状态空间 (24维)
        # 触觉信息(10) + 夹爪状态(2) + 当前力矩(2) + 触觉差分(10)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(24,),
            dtype=np.float32
        )

        # 定义动作空间 (1维)
        self.action_space = spaces.Box(
            low=np.array([-1.0]),
            high=np.array([1.0]),
            shape=(1,),
            dtype=np.float32
        )

        # 内部状态
        self._step_count = 0
        self._grasp_success = False
        self._episode_reward = 0
        self._is_lifting = False
        self._lift_step = 0

        # 前一帧触觉信息（用于计算差分）
        self._prev_finger_forces = np.zeros(10)

        # 前一帧手指间距（用于滑移检测）
        self._prev_finger_gap = 0.0

        # 前一帧力矩（用于力矩变化率惩罚）
        self._prev_torque = 0.0

        # 抓取稳定计数
        self._stable_grasp_count = 0

        # 滑落趋势检测（使用滑动窗口）
        self._force_history = []  # 触觉力历史
        self._gap_history = []  # 指间距历史
        self._torque_history = []  # 力矩历史
        self._history_window = 10  # 滑动窗口大小

        # 异常状态标记
        self._anomaly_detected = False
        self._anomaly_count = 0

        # 接触状态跟踪（用于奖励计算）
        self._had_contact = False
        self._grasp_success_prev = False

        # 随机化参数范围
        self._stiffness_range = (100.0, 50000.0)
        self._friction_range = (0.5, 3.0)
        self._size_range = (0.01, 0.02)  # 半边长（缩小范围）

        # 预计算关节角度
        self._grasp_joint_angles = self._compute_grasp_joint_angles()
        if not self.grasp_only:
            self._lift_joint_angles = self._compute_lift_joint_angles()
        else:
            self._lift_joint_angles = None

    def _compute_grasp_joint_angles(self) -> np.ndarray:
        """预计算抓取位置的关节角度"""
        temp_qpos = self.data.qpos.copy()
        temp_qvel = self.data.qvel.copy()
        temp_ctrl = self.data.ctrl.copy()

        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            self.data.qpos[qpos_addr] = self.HOME_JOINT_ANGLES[i]

        self.data.qpos[self._cube_qpos_addr] = self.CUBE_INIT_POS[0]
        self.data.qpos[self._cube_qpos_addr + 1] = self.CUBE_INIT_POS[1]
        self.data.qpos[self._cube_qpos_addr + 2] = self.CUBE_INIT_POS[2]
        self.data.qpos[self._cube_qpos_addr + 3] = 1.0

        mujoco.mj_forward(self.model, self.data)

        grasp_target = self.CUBE_INIT_POS.copy()
        grasp_target[2] += self.GRASP_HEIGHT_OFFSET

        converged = self.ik_solver.solve(grasp_target)
        if not converged and self.verbose:
            print(f"警告: IK 未收敛，目标位置 {grasp_target}")

        grasp_angles = np.zeros(7)
        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            grasp_angles[i] = self.data.qpos[qpos_addr]

        self.data.qpos[:] = temp_qpos
        self.data.qvel[:] = temp_qvel
        self.data.ctrl[:] = temp_ctrl
        mujoco.mj_forward(self.model, self.data)

        if self.verbose:
            print(f"预计算抓取位置关节角度: {grasp_angles}")
        return grasp_angles

    def _compute_lift_joint_angles(self) -> np.ndarray:
        """预计算抬起位置的关节角度"""
        temp_qpos = self.data.qpos.copy()
        temp_qvel = self.data.qvel.copy()
        temp_ctrl = self.data.ctrl.copy()

        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            self.data.qpos[qpos_addr] = self._grasp_joint_angles[i]

        self.data.qpos[self._cube_qpos_addr] = self.CUBE_INIT_POS[0]
        self.data.qpos[self._cube_qpos_addr + 1] = self.CUBE_INIT_POS[1]
        self.data.qpos[self._cube_qpos_addr + 2] = self.CUBE_INIT_POS[2]
        self.data.qpos[self._cube_qpos_addr + 3] = 1.0

        mujoco.mj_forward(self.model, self.data)

        lift_target = self.CUBE_INIT_POS.copy()
        lift_target[2] += self.GRASP_HEIGHT_OFFSET + self.LIFT_HEIGHT

        converged = self.ik_solver.solve(lift_target)
        if not converged and self.verbose:
            print(f"警告: IK 未收敛，抬起目标位置 {lift_target}")

        lift_angles = np.zeros(7)
        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            lift_angles[i] = self.data.qpos[qpos_addr]

        self.data.qpos[:] = temp_qpos
        self.data.qvel[:] = temp_qvel
        self.data.ctrl[:] = temp_ctrl
        mujoco.mj_forward(self.model, self.data)

        if self.verbose:
            print(f"预计算抬起位置关节角度: {lift_angles}")
        return lift_angles

    def _get_obs(self) -> np.ndarray:
        """获取观测 (24维)

        包含：
        - 触觉信息 (10): 左右手指各5个传感器点法向力
        - 夹爪状态 (2): 手指间距 + 当前位置
        - 当前力矩 (2): 左右手指力矩
        - 触觉差分 (10): 前后帧触觉值变化率（用于检测滑移）
        """
        obs = []

        # 1. 触觉信息 (10)
        finger_info = self.tactile_sensor.get_finger_contact_info()
        current_forces = np.zeros(10)
        for i, name in enumerate(['center', 'top', 'bottom', 'left', 'right']):
            current_forces[i] = finger_info['left']['forces'][name]
            current_forces[i + 5] = finger_info['right']['forces'][name]
        obs.extend(current_forces.tolist())

        # 2. 夹爪状态 (2)
        finger_gap = self.grasp_controller.get_finger_gap()
        obs.append(finger_gap)

        f1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
        obs.append(self.data.qpos[self.model.jnt_qposadr[f1_id]])

        # 3. 当前力矩 (2)
        force1, force2 = self.grasp_controller.get_actuator_force()
        obs.append(force1)
        obs.append(force2)

        # 4. 触觉差分 (10) - 前后帧变化率（用于检测滑移）
        force_diff = current_forces - self._prev_finger_forces
        obs.extend(force_diff.tolist())

        # 更新前一帧
        self._prev_finger_forces = current_forces.copy()

        return np.array(obs, dtype=np.float32)

    def _get_reward(self) -> float:
        """计算奖励

        奖励设计（归一化到合理范围）：
        1. 接触奖励：首次接触给小奖励
        2. 抓取成功奖励：一次性奖励
        3. 稳定夹持奖励：递减奖励，鼓励快速完成
        4. 形变惩罚：指间距变化过大
        5. 滑移检测惩罚
        6. 时间惩罚：鼓励快速完成
        """
        reward = 0.0

        # 获取信息
        contact_summary = self.tactile_sensor.get_contact_summary()
        total_finger_force = contact_summary['total_finger_force']
        finger_gap = self.grasp_controller.get_finger_gap()

        # 1. 接触奖励 - 首次接触给小奖励
        has_contact = total_finger_force > 0
        if has_contact and not self._had_contact:
            reward += 1.0  # 首次接触奖励
        self._had_contact = has_contact

        # 2. 抓取成功奖励 - 一次性
        if self._grasp_success and not self._grasp_success_prev:
            reward += 10.0  # 抓取成功一次性奖励
        self._grasp_success_prev = self._grasp_success

        # 3. 稳定夹持奖励 - 递减，鼓励快速完成
        if self._grasp_success:
            # 递减奖励：前50步高奖励，之后递减
            if self._stable_grasp_count <= 50:
                reward += 0.3  # 前50步：0.3/步
            else:
                reward += 0.1  # 之后：0.1/步

        # 4. 形变惩罚
        gap_change = abs(finger_gap - self._prev_finger_gap)
        if self.flexible and gap_change > self.DEFORMATION_THRESHOLD:
            reward -= 1.0

        # 5. 趋势检测（预防性检测，不惩罚）
        if self.flexible:
            finger_info = self.tactile_sensor.get_finger_contact_info()
            forces = []
            for name in ['center', 'top', 'bottom', 'left', 'right']:
                forces.append(finger_info['left']['forces'][name])
                forces.append(finger_info['right']['forces'][name])
            forces = np.array(forces)

            # 更新历史记录
            self._force_history.append(forces.copy())
            self._gap_history.append(finger_gap)
            self._torque_history.append(self.data.actuator_force[self._finger_act1_id])

            # 保持滑动窗口大小
            if len(self._force_history) > self._history_window:
                self._force_history.pop(0)
                self._gap_history.pop(0)
                self._torque_history.pop(0)

            # 趋势检测（需要足够的历史数据）
            if len(self._force_history) >= self._history_window:
                # 1. 触觉力趋势：连续下降 → 可能滑落
                force_trend = np.polyfit(range(len(self._force_history)),
                                        [np.sum(f) for f in self._force_history], 1)[0]
                self._force_decreasing = force_trend < -0.5  # 力持续下降

                # 2. 指间距趋势：持续增大 → 物体在滑出
                gap_trend = np.polyfit(range(len(self._gap_history)),
                                      self._gap_history, 1)[0]
                self._gap_increasing = gap_trend > 0.0001  # 间距持续增大

                # 3. 力矩变化率：突然大幅变化 → 异常
                torque_changes = np.diff(self._torque_history)
                self._torque_unstable = np.any(np.abs(torque_changes) > 50.0)

                # 4. 触觉信号梯度：高频变化 → 振动/滑移
                force_gradients = np.diff([np.sum(f) for f in self._force_history])
                self._force_vibrating = np.std(force_gradients) > 2.0

                # 5. 触觉中心（CoP）检测：平行滑动时压力中心下移
                # 传感器竖直坐标（假设等距分布，从上到下）
                sensor_z = np.array([0.02, 0.01, 0.0, -0.01, -0.02,
                                     0.02, 0.01, 0.0, -0.01, -0.02])
                total_force = np.sum(forces)
                if total_force > 0:
                    cop_z = np.sum(sensor_z * forces) / total_force
                else:
                    cop_z = 0.0
                # 与上一帧比较，检测CoP下移
                if not hasattr(self, '_prev_cop_z'):
                    self._prev_cop_z = cop_z
                cop_change = cop_z - self._prev_cop_z
                self._cop_shifting = cop_change < -0.005  # CoP下移超过5mm
                self._prev_cop_z = cop_z

                # 6. 触觉差分方差：接触点变化（平行滑动）
                force_diff_variance = np.var(forces - self._prev_finger_forces)
                self._contact_shifting = force_diff_variance > 30.0

                # 标记异常状态
                self._anomaly_detected = (
                    self._force_decreasing or
                    self._gap_increasing or
                    self._torque_unstable or
                    self._force_vibrating or
                    self._cop_shifting or
                    self._contact_shifting
                )

                if self._anomaly_detected:
                    self._anomaly_count += 1
                    # 异常状态惩罚（鼓励策略学习更大的力矩来对抗）
                    reward -= 0.5  # 每次异常惩罚0.5

        # 6. 抬升奖励 - 持续奖励
        if not self.grasp_only and self._is_lifting:
            if self._grasp_success:
                # 持续抬起奖励：每步给小奖励
                reward += 1.0  # 增加抬起奖励
                # 高度奖励：物体越高奖励越大
                cube_height = self.soft_cube.get_position()[2]
                if cube_height > 0.03:  # 超过初始高度
                    reward += (cube_height - 0.02) * 15.0  # 增加高度奖励
            else:
                # 物体掉落惩罚
                reward -= 10.0  # 增加掉落惩罚

        # 7. 时间惩罚
        reward -= 0.005  # 减少时间惩罚

        # 更新前一帧
        self._prev_finger_gap = finger_gap

        return reward

    def _check_done(self) -> bool:
        """检查是否结束"""
        if self._step_count >= self.max_steps:
            return True

        cube_pos = self.soft_cube.get_position()
        if cube_pos[2] < -0.1:
            return True

        return False

    def _randomize_object(self):
        """随机化物体参数（柔性模式）"""
        if not self.flexible:
            return

        # 随机刚度
        stiffness = np.random.uniform(*self._stiffness_range)
        self.soft_cube.set_stiffness(stiffness)

        # 随机摩擦
        friction = np.random.uniform(*self._friction_range)
        cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
        self.model.geom_friction[cube_geom_id, 0] = friction

        # 随机尺寸
        size = np.random.uniform(*self._size_range)
        self.model.geom_size[cube_geom_id] = [size, size, size]

        if self.verbose:
            print(f"随机化: 刚度={stiffness:.0f}, 摩擦={friction:.2f}, 半边长={size:.4f}")

    def _get_gripper_center(self) -> np.ndarray:
        """获取夹爪中心点"""
        left_center_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_center"
        )
        right_center_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_center"
        )
        left_pos = self.data.site_xpos[left_center_id].copy()
        right_pos = self.data.site_xpos[right_center_id].copy()
        return (left_pos + right_pos) / 2.0

    def _update_markers(self):
        """更新调试标记位置"""
        if self._viewer is None or not self._viewer_running:
            return

        gripper_center = self._get_gripper_center()
        cube_center = self.soft_cube.get_position()

        self._viewer.user_scn.geoms[0].pos[:] = gripper_center
        self._viewer.user_scn.geoms[1].pos[:] = cube_center

    def _start_viewer(self):
        """启动可视化"""
        if self._viewer is not None:
            return

        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._viewer.cam.lookat[:] = [0.5, 0.0, 0.2]
        self._viewer.cam.distance = 1.5
        self._viewer.cam.azimuth = 90
        self._viewer.cam.elevation = -20

        self._viewer.user_scn.ngeom = 2
        red = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)

        mujoco.mjv_initGeom(
            self._viewer.user_scn.geoms[0],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.008, 0.0, 0.0]),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=red,
        )

        mujoco.mjv_initGeom(
            self._viewer.user_scn.geoms[1],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.008, 0.0, 0.0]),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=red,
        )

        self._viewer_running = True
        if self.verbose:
            print("可视化窗口已启动")

    def reset(self, seed=None, options=None):
        """重置环境

        Parameters
        ----------
        seed : int, optional
            随机种子
        options : dict, optional
            选项，可覆盖 flexible 设置
        """
        super().reset(seed=seed)

        # 允许通过 options 覆盖 flexible 设置
        if options and 'flexible' in options:
            self.flexible = options['flexible']

        mujoco.mj_resetData(self.model, self.data)

        # 设置机械臂到抓取位置
        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            self.data.qpos[qpos_addr] = self._grasp_joint_angles[i]
            act_id = self._arm_act_ids[i]
            self.data.ctrl[act_id] = self._grasp_joint_angles[i]

        # 设置立方体位置
        self.data.qpos[self._cube_qpos_addr] = self.CUBE_INIT_POS[0]
        self.data.qpos[self._cube_qpos_addr + 1] = self.CUBE_INIT_POS[1]
        self.data.qpos[self._cube_qpos_addr + 2] = self.CUBE_INIT_POS[2]
        self.data.qpos[self._cube_qpos_addr + 3] = 1.0

        # 随机化物体参数（柔性模式）
        if self.flexible:
            self._randomize_object()
        else:
            self.soft_cube.set_stiffness(SoftCube.DEFAULT_STIFFNESS)

        # 打开夹爪
        self.grasp_controller.open_gripper()

        mujoco.mj_forward(self.model, self.data)

        # 重置内部状态
        self._step_count = 0
        self._grasp_success = False
        self._episode_reward = 0
        self._is_lifting = False
        self._lift_step = 0
        self._stable_grasp_count = 0

        # 重置前一帧
        self._prev_finger_forces = np.zeros(10)
        self._prev_finger_gap = self.grasp_controller.get_finger_gap()
        self._prev_torque = 0.0

        # 重置接触状态跟踪
        self._had_contact = False
        self._grasp_success_prev = False

        # 重置趋势检测
        self._force_history = []
        self._gap_history = []
        self._torque_history = []
        self._anomaly_detected = False
        self._anomaly_count = 0

        # 启动可视化
        if self.render_mode == 'human':
            self._start_viewer()

        self._update_markers()

        if self._viewer is not None and self._viewer_running:
            self._viewer.sync()

        obs = self._get_obs()
        info = {
            'cube_position': self.soft_cube.get_position(),
            'stiffness': self.soft_cube.get_stiffness(),
            'flexible': self.flexible,
        }

        return obs, info

    def step(self, action):
        """执行一步

        直接控制力矩输出，而非通过kp间接控制。
        action[0] ∈ [-1, 1] 映射到力矩 [0, MAX_SAFE_TORQUE]
        """
        # 力矩映射：action ∈ [-1, 1] → torque ∈ [0, MAX_SAFE_TORQUE]
        # 使用sigmoid-like映射，确保力矩不会太小
        action_val = np.clip(action[0], -1.0, 1.0)
        # 映射到 [0.1, 1.0] 范围，确保最小力矩
        torque_ratio = 0.1 + 0.9 * (action_val + 1.0) / 2.0  # [0.1, 1.0]
        target_torque = torque_ratio * self.MAX_SAFE_TORQUE

        # 异常时自动增加力矩
        if self._anomaly_detected and self._grasp_success:
            # 异常时强制使用较大力矩
            target_torque = max(target_torque, self.MAX_SAFE_TORQUE * 0.5)
            # 根据异常次数增加力矩
            anomaly_boost = min(0.3, self._anomaly_count * 0.005)
            target_torque = min(target_torque * (1.0 + anomaly_boost), self.MAX_SAFE_TORQUE)

        # 设置kp（用于位置控制）
        base_kp = self.grasp_controller.KP_CLOSE
        self.grasp_controller.set_kp(base_kp)

        # 直接设置力矩（通过ctrl值）
        # 力矩 = kp * (ctrl - qpos)
        # 为了获得target_torque，需要设置 ctrl = qpos - target_torque / kp
        f1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
        current_qpos = self.data.qpos[self.model.jnt_qposadr[f1_id]]
        ctrl_value = current_qpos - target_torque / base_kp
        ctrl_value = np.clip(ctrl_value, -0.01, 0.04)  # 限制范围

        self.data.ctrl[self._finger_act1_id] = ctrl_value

        # 判断是否进入抬起阶段
        if not self.grasp_only and self._grasp_success and not self._is_lifting:
            self._is_lifting = True
            self._lift_step = 0
            if self.verbose:
                print(f"步骤 {self._step_count}: 抓取成功，开始抬起")

        # 设置机械臂位置
        if self._is_lifting and not self.grasp_only:
            for i, act_id in enumerate(self._arm_act_ids):
                self.data.ctrl[act_id] = self._lift_joint_angles[i]
            self._lift_step += 1
        else:
            for i, act_id in enumerate(self._arm_act_ids):
                self.data.ctrl[act_id] = self._grasp_joint_angles[i]

        # 仿真步进
        mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # 检测抓取成功
        if not self._grasp_success:
            self._grasp_success = self.grasp_controller.check_physical_cube_grasp()

        # 更新稳定计数
        if self._grasp_success:
            self._stable_grasp_count += 1

        obs = self._get_obs()
        reward = self._get_reward()
        self._episode_reward += reward

        done = self._check_done()
        truncated = self._step_count >= self.max_steps

        info = {
            'grasp_success': self._grasp_success,
            'cube_position': self.soft_cube.get_position(),
            'stiffness': self.soft_cube.get_stiffness(),
            'deformation': self.soft_cube.get_deformation(),
            'episode_reward': self._episode_reward,
            'torque_delta': action[0],
            'kp': base_kp,
            'target_torque': target_torque,
            'is_lifting': self._is_lifting,
            'lift_step': self._lift_step,
            'stable_grasp_count': self._stable_grasp_count,
            'flexible': self.flexible,
            'anomaly_detected': self._anomaly_detected,
            'anomaly_count': self._anomaly_count,
        }

        self._update_markers()

        if self._viewer is not None and self._viewer_running:
            self._viewer.sync()

        return obs, reward, done, truncated, info

    def render(self):
        """渲染"""
        if self.render_mode == 'human':
            if self._viewer is None:
                self._start_viewer()
        elif self.render_mode == 'rgb_array':
            return self._render_rgb_array()

    def _render_rgb_array(self) -> np.ndarray:
        """渲染为 RGB 数组"""
        renderer = mujoco.Renderer(self.model, height=480, width=640)
        renderer.update_scene(self.data)
        pixels = renderer.render()
        renderer.close()
        return pixels

    def close(self):
        """关闭环境"""
        self._viewer_running = False
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def set_stiffness(self, stiffness: float):
        """设置立方体刚度"""
        self.soft_cube.set_stiffness(stiffness)

    def get_stiffness(self) -> float:
        """获取当前刚度"""
        return self.soft_cube.get_stiffness()

    def get_alignment_info(self) -> dict:
        """获取对齐信息"""
        gripper_center = self._get_gripper_center()
        cube_center = self.soft_cube.get_position()
        distance = np.linalg.norm(gripper_center - cube_center)

        return {
            'gripper_center': gripper_center,
            'cube_center': cube_center,
            'distance': distance,
        }


# 注册环境
gym.register(
    id='CubeGraspRL-v0',
    entry_point='cube_grasp_rl_env:CubeGraspRLEnv',
    max_episode_steps=500,
)
