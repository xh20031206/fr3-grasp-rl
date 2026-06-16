"""Soft cube manager for adjustable stiffness simulation.

This module provides a SoftCube class that allows dynamic adjustment
of the cube's stiffness parameters in MuJoCo simulation.

Stiffness is controlled through solref parameters:
  - solref[0]: time constant (lower = stiffer)
  - solref[1]: damping ratio

The relationship: stiffness ≈ 1 / (solref[0] * solref[1])
"""

import numpy as np
import mujoco


class SoftCube:
    """柔性立方体管理器

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model containing the cube.
    data : mujoco.MjData
        MuJoCo data instance.
    """

    # 刚度范围 (N/m)
    MIN_STIFFNESS = 100.0
    MAX_STIFFNESS = 50000.0
    DEFAULT_STIFFNESS = 10000.0

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        # 获取立方体几何体 ID
        self._cube_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"
        )
        if self._cube_geom_id < 0:
            raise ValueError("Cube geom 'cube_geom' not found in model")

        # 获取立方体 body ID
        self._cube_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "cube"
        )
        if self._cube_body_id < 0:
            raise ValueError("Cube body 'cube' not found in model")

        # 获取立方体关节 ID (free joint)
        self._cube_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free"
        )
        if self._cube_joint_id < 0:
            raise ValueError("Cube joint 'cube_free' not found in model")

        # 获取 qpos 地址
        self._cube_qpos_addr = model.jnt_qposadr[self._cube_joint_id]

        # 存储原始 solref 参数
        self._original_solref = model.geom_solref[self._cube_geom_id].copy()

        # 当前刚度
        self._current_stiffness = self.DEFAULT_STIFFNESS

    @property
    def current_stiffness(self) -> float:
        """当前刚度值 (N/m)"""
        return self._current_stiffness

    def set_stiffness(self, stiffness: float):
        """设置立方体刚度

        Parameters
        ----------
        stiffness : float
            刚度值 (N/m), 范围 [MIN_STIFFNESS, MAX_STIFFNESS]
        """
        # 限制范围
        stiffness = np.clip(stiffness, self.MIN_STIFFNESS, self.MAX_STIFFNESS)
        self._current_stiffness = stiffness

        # 计算 solref 参数
        # stiffness ≈ 1 / (solref[0] * solref[1])
        # 假设 damping_ratio = 1.0 (临界阻尼)
        damping_ratio = 1.0
        time_constant = 1.0 / (stiffness * damping_ratio)

        # 限制 time_constant 范围 (MuJoCo 要求 > 0)
        time_constant = max(time_constant, 0.0001)

        # 更新 solref 参数
        self.model.geom_solref[self._cube_geom_id, 0] = time_constant
        self.model.geom_solref[self._cube_geom_id, 1] = damping_ratio

    def get_stiffness(self) -> float:
        """获取当前刚度值

        Returns
        -------
        float
            当前刚度值 (N/m)
        """
        return self._current_stiffness

    def get_position(self) -> np.ndarray:
        """获取立方体位置

        Returns
        -------
        np.ndarray
            立方体中心位置 [x, y, z]
        """
        return self.data.xpos[self._cube_body_id].copy()

    def get_orientation(self) -> np.ndarray:
        """获取立方体姿态

        Returns
        -------
        np.ndarray
            立方体四元数 [w, x, y, z]
        """
        return self.data.xquat[self._cube_body_id].copy()

    def get_velocity(self) -> np.ndarray:
        """获取立方体速度

        Returns
        -------
        np.ndarray
            立方体线速度 [vx, vy, vz]
        """
        # 获取立方体 body 的速度
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
            self._cube_body_id, vel, 0
        )
        return vel[:3]  # 只返回线速度

    def get_deformation(self) -> float:
        """估算立方体变形量

        通过比较当前尺寸和原始尺寸来估算变形。
        注意：在刚体仿真中，这是通过接触深度来估算的。

        Returns
        -------
        float
            估算的变形量 (米)
        """
        # 获取接触信息
        deformation = 0.0
        cube_geom = self._cube_geom_id

        # 检查所有接触
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 == cube_geom or contact.geom2 == cube_geom:
                # 获取接触深度
                # MuJoCo 的接触深度是负值表示穿透
                depth = contact.dist
                if depth < 0:
                    deformation = max(deformation, abs(depth))

        return deformation

    def get_contact_force(self) -> np.ndarray:
        """获取立方体受到的总接触力

        Returns
        -------
        np.ndarray
            总接触力 [fx, fy, fz]
        """
        total_force = np.zeros(3)
        cube_geom = self._cube_geom_id

        # 检查所有接触
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 == cube_geom or contact.geom2 == cube_geom:
                # 获取接触力
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                # 只取前三个分量 (力)
                total_force += force[:3]

        return total_force

    def reset_position(self, pos: np.ndarray = None):
        """重置立方体位置

        Parameters
        ----------
        pos : np.ndarray, optional
            目标位置 [x, y, z], 默认为 [0.6, 0, 0.02]
        """
        if pos is None:
            pos = np.array([0.6, 0.0, 0.02])

        # 设置位置
        self.data.qpos[self._cube_qpos_addr] = pos[0]
        self.data.qpos[self._cube_qpos_addr + 1] = pos[1]
        self.data.qpos[self._cube_qpos_addr + 2] = pos[2]

        # 设置四元数 (单位四元数)
        self.data.qpos[self._cube_qpos_addr + 3] = 1.0
        self.data.qpos[self._cube_qpos_addr + 4] = 0.0
        self.data.qpos[self._cube_qpos_addr + 5] = 0.0
        self.data.qpos[self._cube_qpos_addr + 6] = 0.0

        # 清零速度
        joint_id = self._cube_joint_id
        dof_addr = self.model.jnt_dofadr[joint_id]
        self.data.qvel[dof_addr:dof_addr + 6] = 0.0

    def randomize_stiffness(self):
        """随机化刚度值 (用于训练)"""
        # 在对数尺度上随机采样
        log_min = np.log10(self.MIN_STIFFNESS)
        log_max = np.log10(self.MAX_STIFFNESS)
        log_stiffness = np.random.uniform(log_min, log_max)
        stiffness = 10 ** log_stiffness
        self.set_stiffness(stiffness)
        return stiffness

    def get_state(self) -> dict:
        """获取立方体完整状态

        Returns
        -------
        dict
            包含位置、姿态、速度、刚度、变形等信息
        """
        return {
            'position': self.get_position(),
            'orientation': self.get_orientation(),
            'velocity': self.get_velocity(),
            'stiffness': self.get_stiffness(),
            'deformation': self.get_deformation(),
            'contact_force': self.get_contact_force(),
        }
