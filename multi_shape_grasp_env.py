"""多形状物体抓取强化学习环境

基于 cube_grasp_rl_env.py，支持多种物体形状：
- cube: 立方体
- sphere: 球体
- cylinder: 圆柱体
- small_cube: 小立方体
- large_cube: 大立方体
- rectangular: 长方体
- ellipsoid: 椭球体

状态空间 (24维)：仅触觉信息，不依赖物体形状
动作空间 (1维)：力矩控制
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
from object_manager import ObjectManager


class MultiShapeGraspEnv(gym.Env):
    """多形状物体抓取强化学习环境

    状态空间 (24维) - 仅依赖夹爪传感器:
        - 触觉信息 (10): 左右手指各5个传感器点法向力
        - 夹爪状态 (2): 手指间距 + 当前位置
        - 当前力矩 (2): 左右手指力矩
        - 触觉差分 (10): 前后帧触觉值变化率

    动作空间 (1维):
        - 力矩控制 [-1, 1]

    物体形状:
        - 支持7种不同形状
        - 训练时随机化形状
        - 测试时可指定形状
    """

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 50}

    # 机械臂关节名称
    JOINT_NAMES = [f"fr3v2_joint{i}" for i in range(1, 8)]

    # 初始关节角度 (home position)
    HOME_JOINT_ANGLES = np.array([0, 0, 0, -1.57079, 0, 1.57079, 0])

    # 立方体初始位置
    CUBE_INIT_POS = np.array([0.6, 0.0, 0.02])

    # 抓取位置高度偏移（物体上方 5mm）
    GRASP_HEIGHT_OFFSET = 0.005

    # 抬起高度
    LIFT_HEIGHT = 0.10  # 10cm

    # 安全力矩限制 (N·m)
    MAX_SAFE_TORQUE = 60.0

    def __init__(self, render_mode='human', max_steps=500,
                 grasp_only=True, flexible=False, multi_shape=True,
                 randomize_shape=True, verbose=True):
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
            True: 启用柔性物体模式（参数随机化）
            False: 刚性物体模式
        multi_shape : bool
            True: 启用多形状模式
            False: 只使用立方体
        randomize_shape : bool
            True: 训练时随机化形状
            False: 使用固定形状
        verbose : bool
            是否打印信息
        """
        super().__init__()

        self.render_mode = render_mode
        self.max_steps = max_steps
        self.grasp_only = grasp_only
        self.flexible = flexible
        self.multi_shape = multi_shape
        self.randomize_shape = randomize_shape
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
        self.object_manager = ObjectManager(self.model, self.data, verbose=verbose)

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

        # 定义状态空间 (24维)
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
        self._stable_grasp_count = 0

        # 前一帧信息
        self._prev_finger_forces = np.zeros(10)
        self._prev_finger_gap = 0.0
        self._prev_torque = 0.0

        # 滑落趋势检测
        self._force_history = []
        self._gap_history = []
        self._torque_history = []
        self._history_window = 10
        self._anomaly_detected = False
        self._anomaly_count = 0

        # 接触状态跟踪
        self._had_contact = False
        self._grasp_success_prev = False

        # 当前物体形状
        self._current_shape = 'cube'

        # 预计算关节角度
        self._grasp_joint_angles = self._compute_grasp_joint_angles()
        if not self.grasp_only:
            self._lift_joint_angles = self._compute_lift_joint_angles()
        else:
            self._lift_joint_angles = None

        if self.verbose:
            print(f"多形状抓取环境初始化完成")
            print(f"  多形状模式: {multi_shape}")
            print(f"  随机化形状: {randomize_shape}")
            print(f"  支持形状: {list(ObjectManager.SHAPES.keys())}")

    def _compute_grasp_joint_angles(self) -> np.ndarray:
        """预计算抓取位置的关节角度

        根据物体大小调整抓取高度
        """
        temp_qpos = self.data.qpos.copy()
        temp_qvel = self.data.qvel.copy()
        temp_ctrl = self.data.ctrl.copy()

        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            self.data.qpos[qpos_addr] = self.HOME_JOINT_ANGLES[i]

        # 稳定放置物体
        self.object_manager.place_object_on_ground('cube')

        mujoco.mj_forward(self.model, self.data)

        # 计算抓取目标位置（物体上方 GRASP_HEIGHT_OFFSET）
        obj_pos = self.CUBE_INIT_POS.copy()
        obj_pos[2] = self.object_manager.get_height_offset('cube')
        grasp_target = obj_pos.copy()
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

        obj_pos = self.CUBE_INIT_POS.copy()
        self.object_manager.set_object_position(obj_pos)
        self.object_manager.set_object_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))

        mujoco.mj_forward(self.model, self.data)

        lift_target = obj_pos.copy()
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
        """获取观测 (24维)"""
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

        # 4. 触觉差分 (10)
        force_diff = current_forces - self._prev_finger_forces
        obs.extend(force_diff.tolist())

        self._prev_finger_forces = current_forces.copy()

        return np.array(obs, dtype=np.float32)

    def _get_reward(self) -> float:
        """计算奖励"""
        reward = 0.0

        contact_summary = self.tactile_sensor.get_contact_summary()
        total_finger_force = contact_summary['total_finger_force']
        finger_gap = self.grasp_controller.get_finger_gap()

        # 1. 接触奖励
        has_contact = total_finger_force > 0
        if has_contact and not self._had_contact:
            reward += 1.0
        self._had_contact = has_contact

        # 2. 抓取成功奖励
        if self._grasp_success and not self._grasp_success_prev:
            reward += 10.0
        self._grasp_success_prev = self._grasp_success

        # 3. 稳定夹持奖励
        if self._grasp_success:
            if self._stable_grasp_count <= 50:
                reward += 0.3
            else:
                reward += 0.1

        # 4. 形变惩罚
        gap_change = abs(finger_gap - self._prev_finger_gap)
        if self.flexible and gap_change > 0.008:
            reward -= 1.0

        # 5. 趋势检测
        if self.flexible:
            finger_info = self.tactile_sensor.get_finger_contact_info()
            forces = []
            for name in ['center', 'top', 'bottom', 'left', 'right']:
                forces.append(finger_info['left']['forces'][name])
                forces.append(finger_info['right']['forces'][name])
            forces = np.array(forces)

            self._force_history.append(forces.copy())
            self._gap_history.append(finger_gap)
            self._torque_history.append(self.data.actuator_force[self._finger_act1_id])

            if len(self._force_history) > self._history_window:
                self._force_history.pop(0)
                self._gap_history.pop(0)
                self._torque_history.pop(0)

            if len(self._force_history) >= self._history_window:
                force_trend = np.polyfit(range(len(self._force_history)),
                                        [np.sum(f) for f in self._force_history], 1)[0]
                gap_trend = np.polyfit(range(len(self._gap_history)),
                                      self._gap_history, 1)[0]
                torque_changes = np.diff(self._torque_history)
                force_gradients = np.diff([np.sum(f) for f in self._force_history])

                self._anomaly_detected = (
                    force_trend < -0.5 or
                    gap_trend > 0.0001 or
                    np.any(np.abs(torque_changes) > 50.0) or
                    np.std(force_gradients) > 2.0
                )

                if self._anomaly_detected:
                    self._anomaly_count += 1
                    reward -= 0.5

        # 6. 抬升奖励
        if not self.grasp_only and self._is_lifting:
            if self._grasp_success:
                reward += 1.0
                cube_height = self.object_manager.get_object_position()[2]
                if cube_height > 0.03:
                    reward += (cube_height - 0.02) * 15.0
            else:
                reward -= 10.0

        # 7. 时间惩罚
        reward -= 0.005

        self._prev_finger_gap = finger_gap
        return reward

    def _check_done(self) -> bool:
        """检查是否结束"""
        if self._step_count >= self.max_steps:
            return True

        obj_pos = self.object_manager.get_object_position()
        if obj_pos[2] < -0.1:
            return True

        return False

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
        obj_pos = self.object_manager.get_object_position()

        self._viewer.user_scn.geoms[0].pos[:] = gripper_center
        self._viewer.user_scn.geoms[1].pos[:] = obj_pos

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
        """重置环境"""
        super().reset(seed=seed)

        # 允许通过 options 覆盖形状设置
        if options and 'shape' in options:
            self._current_shape = options['shape']
        elif self.multi_shape and self.randomize_shape:
            # 随机选择可夹取的形状
            graspable_shapes = self.object_manager.get_graspable_shapes()
            self._current_shape = np.random.choice(graspable_shapes)
        # 否则保持当前形状（由 set_shape 设置）

        mujoco.mj_resetData(self.model, self.data)

        # 重新设置形状（mj_resetData 会重置形状）
        self.object_manager.set_shape(self._current_shape)

        # 设置机械臂到抓取位置
        for i, name in enumerate(self.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_addr = self.model.jnt_qposadr[jnt_id]
            self.data.qpos[qpos_addr] = self._grasp_joint_angles[i]
            act_id = self._arm_act_ids[i]
            self.data.ctrl[act_id] = self._grasp_joint_angles[i]

        # 稳定放置物体（直接在地面上，设置速度为0防止滚动）
        self.object_manager.place_object_on_ground(self._current_shape)

        # 随机化参数（柔性模式）
        if self.flexible:
            stiffness = np.random.uniform(100.0, 50000.0)
            self.soft_cube.set_stiffness(stiffness)
            friction = np.random.uniform(0.5, 3.0)
            cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
            self.model.geom_friction[cube_geom_id, 0] = friction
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

        self._prev_finger_forces = np.zeros(10)
        self._prev_finger_gap = self.grasp_controller.get_finger_gap()
        self._prev_torque = 0.0

        self._force_history = []
        self._gap_history = []
        self._torque_history = []
        self._anomaly_detected = False
        self._anomaly_count = 0

        self._had_contact = False
        self._grasp_success_prev = False

        # 启动可视化
        if self.render_mode == 'human':
            self._start_viewer()

        self._update_markers()

        if self._viewer is not None and self._viewer_running:
            self._viewer.sync()

        obs = self._get_obs()
        info = {
            'cube_position': self.object_manager.get_object_position(),
            'stiffness': self.soft_cube.get_stiffness(),
            'flexible': self.flexible,
            'shape': self._current_shape,
        }

        return obs, info

    def step(self, action):
        """执行一步"""
        # 力矩映射
        action_val = np.clip(action[0], -1.0, 1.0)
        torque_ratio = 0.1 + 0.9 * (action_val + 1.0) / 2.0
        target_torque = torque_ratio * self.MAX_SAFE_TORQUE

        if self._anomaly_detected and self._grasp_success:
            target_torque = max(target_torque, self.MAX_SAFE_TORQUE * 0.5)
            anomaly_boost = min(0.3, self._anomaly_count * 0.005)
            target_torque = min(target_torque * (1.0 + anomaly_boost), self.MAX_SAFE_TORQUE)

        base_kp = self.grasp_controller.KP_CLOSE
        self.grasp_controller.set_kp(base_kp)

        f1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
        current_qpos = self.data.qpos[self.model.jnt_qposadr[f1_id]]
        ctrl_value = current_qpos - target_torque / base_kp
        ctrl_value = np.clip(ctrl_value, -0.01, 0.04)

        self.data.ctrl[self._finger_act1_id] = ctrl_value

        if not self.grasp_only and self._grasp_success and not self._is_lifting:
            self._is_lifting = True
            self._lift_step = 0
            if self.verbose:
                print(f"步骤 {self._step_count}: 抓取成功，开始抬起")

        if self._is_lifting and not self.grasp_only:
            for i, act_id in enumerate(self._arm_act_ids):
                self.data.ctrl[act_id] = self._lift_joint_angles[i]
            self._lift_step += 1
        else:
            for i, act_id in enumerate(self._arm_act_ids):
                self.data.ctrl[act_id] = self._grasp_joint_angles[i]

        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        if not self._grasp_success:
            self._grasp_success = self.grasp_controller.check_physical_cube_grasp()

        if self._grasp_success:
            self._stable_grasp_count += 1

        obs = self._get_obs()
        reward = self._get_reward()
        self._episode_reward += reward

        done = self._check_done()
        truncated = self._step_count >= self.max_steps

        info = {
            'grasp_success': self._grasp_success,
            'cube_position': self.object_manager.get_object_position(),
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
            'shape': self._current_shape,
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

    def set_shape(self, shape_name: str):
        """设置物体形状"""
        self._current_shape = shape_name
        self.object_manager.set_shape(shape_name)

    def get_shape(self) -> str:
        """获取当前物体形状"""
        return self._current_shape

    def get_supported_shapes(self) -> list:
        """获取支持的物体形状列表"""
        return list(ObjectManager.SHAPES.keys())


# 注册环境
gym.register(
    id='MultiShapeGrasp-v0',
    entry_point='multi_shape_grasp_env:MultiShapeGraspEnv',
    max_episode_steps=500,
)
