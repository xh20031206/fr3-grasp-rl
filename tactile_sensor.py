"""Tactile sensor module for reading touch sensor data from MuJoCo.

This module provides a TactileSensor class that reads and processes
touch sensor data from the gripper fingers and cube surface.
"""

import numpy as np
import mujoco


class TactileSensor:
    """触觉传感器管理器

    读取和处理来自夹爪指尖和立方体表面的触觉传感器数据。

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model containing the sensors.
    data : mujoco.MjData
        MuJoCo data instance.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        # 左手指触觉传感器 ID (5 个点)
        self._left_sensor_ids = {
            'center': self._get_sensor_id("touch_left_center"),
            'top': self._get_sensor_id("touch_left_top"),
            'bottom': self._get_sensor_id("touch_left_bottom"),
            'left': self._get_sensor_id("touch_left_left"),
            'right': self._get_sensor_id("touch_left_right"),
        }

        # 右手指触觉传感器 ID (5 个点)
        self._right_sensor_ids = {
            'center': self._get_sensor_id("touch_right_center"),
            'top': self._get_sensor_id("touch_right_top"),
            'bottom': self._get_sensor_id("touch_right_bottom"),
            'left': self._get_sensor_id("touch_right_left"),
            'right': self._get_sensor_id("touch_right_right"),
        }

        # 左手指 site ID (用于获取位置)
        self._left_site_ids = {
            'center': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_center"),
            'top': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_top"),
            'bottom': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_bottom"),
            'left': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_left"),
            'right': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_right"),
        }

        # 右手指 site ID (用于获取位置)
        self._right_site_ids = {
            'center': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_center"),
            'top': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_top"),
            'bottom': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_bottom"),
            'left': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_left"),
            'right': mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_right"),
        }

    def _get_sensor_id(self, sensor_name: str) -> int:
        """获取传感器 ID"""
        sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name
        )
        if sensor_id < 0:
            raise ValueError(f"Sensor '{sensor_name}' not found in model")
        return sensor_id

    def _get_sensor_value(self, sensor_id: int) -> float:
        """获取传感器值"""
        # 获取传感器在 sensordata 中的地址
        sensor_adr = self.model.sensor_adr[sensor_id]
        return float(self.data.sensordata[sensor_adr])

    def get_finger_touch(self) -> tuple:
        """获取夹爪指尖触觉数据

        使用接触力传感器读取数据。如果传感器返回 0，则从 MuJoCo 接触中计算。

        Returns
        -------
        tuple
            (left_forces, right_forces): 两个指尖的接触力字典
        """
        # 先尝试从传感器读取
        left_forces = {}
        for name, sensor_id in self._left_sensor_ids.items():
            left_forces[name] = self._get_sensor_value(sensor_id)

        right_forces = {}
        for name, sensor_id in self._right_sensor_ids.items():
            right_forces[name] = self._get_sensor_value(sensor_id)

        # 如果传感器返回 0，从 MuJoCo 接触中计算
        left_total = sum(left_forces.values())
        right_total = sum(right_forces.values())

        if left_total == 0 and right_total == 0:
            # 从接触中计算力
            left_forces, right_forces = self._calculate_forces_from_contacts()

        return left_forces, right_forces

    def _calculate_forces_from_contacts(self) -> tuple:
        """从 MuJoCo 接触中计算指尖力

        Returns
        -------
        tuple
            (left_forces, right_forces): 两个指尖的接触力字典
        """
        left_forces = {name: 0.0 for name in self._left_sensor_ids.keys()}
        right_forces = {name: 0.0 for name in self._right_sensor_ids.keys()}

        # 获取碰撞体 ID
        left_finger_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_collision"
        )
        right_finger_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_collision"
        )

        # 遍历接触
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1, geom2 = contact.geom1, contact.geom2

            # 检查是否是左手指接触
            if geom1 == left_finger_geom or geom2 == left_finger_geom:
                # 获取接触力
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                force_magnitude = np.linalg.norm(force[:3])

                # 分配到各个传感器点 (简化：平均分配)
                for name in left_forces:
                    left_forces[name] += force_magnitude / 5.0

            # 检查是否是右手指接触
            if geom1 == right_finger_geom or geom2 == right_finger_geom:
                # 获取接触力
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                force_magnitude = np.linalg.norm(force[:3])

                # 分配到各个传感器点 (简化：平均分配)
                for name in right_forces:
                    right_forces[name] += force_magnitude / 5.0

        return left_forces, right_forces

    def get_finger_total_force(self) -> tuple:
        """获取夹爪指尖总接触力

        Returns
        -------
        tuple
            (left_total, right_total): 两个指尖的总接触力 (标量, N)
        """
        left_forces, right_forces = self.get_finger_touch()
        left_total = sum(left_forces.values())
        right_total = sum(right_forces.values())
        return left_total, right_total

    def get_finger_contact_info(self) -> dict:
        """获取夹爪指尖详细接触信息

        Returns
        -------
        dict
            包含接触位置、力、法向量等信息
        """
        info = {
            'left': {
                'forces': {},
                'total_force': 0.0,
                'positions': {},
                'center_position': np.zeros(3),
                'normal': np.zeros(3),
            },
            'right': {
                'forces': {},
                'total_force': 0.0,
                'positions': {},
                'center_position': np.zeros(3),
                'normal': np.zeros(3),
            }
        }

        # 获取各个传感器的力
        left_forces, right_forces = self.get_finger_touch()
        info['left']['forces'] = left_forces
        info['left']['total_force'] = sum(left_forces.values())
        info['right']['forces'] = right_forces
        info['right']['total_force'] = sum(right_forces.values())

        # 获取各个传感器的位置
        for name, site_id in self._left_site_ids.items():
            info['left']['positions'][name] = self.data.site_xpos[site_id].copy()
        info['left']['center_position'] = self.data.site_xpos[self._left_site_ids['center']].copy()

        for name, site_id in self._right_site_ids.items():
            info['right']['positions'][name] = self.data.site_xpos[site_id].copy()
        info['right']['center_position'] = self.data.site_xpos[self._right_site_ids['center']].copy()

        # 从 MuJoCo 接触中获取更多信息
        left_finger_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_collision"
        )
        right_finger_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_collision"
        )
        cube_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"
        )

        # 遍历接触，找到指尖与立方体的接触
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1, geom2 = contact.geom1, contact.geom2

            # 检查是否是指尖与立方体的接触
            is_left_contact = (geom1 == left_finger_geom and geom2 == cube_geom) or \
                              (geom1 == cube_geom and geom2 == left_finger_geom)
            is_right_contact = (geom1 == right_finger_geom and geom2 == cube_geom) or \
                               (geom1 == cube_geom and geom2 == right_finger_geom)

            if is_left_contact:
                # 获取接触帧 (法向量)
                info['left']['normal'] = contact.frame[:3].copy()
            elif is_right_contact:
                info['right']['normal'] = contact.frame[:3].copy()

        return info

    def detect_contact(self) -> bool:
        """检测是否有接触

        Returns
        -------
        bool
            如果任何传感器检测到接触则返回 True
        """
        left_forces, right_forces = self.get_finger_touch()

        # 检查指尖 (字典形式)
        for force in left_forces.values():
            if force > 0:
                return True
        for force in right_forces.values():
            if force > 0:
                return True

        return False

    def detect_slip(self, prev_positions: dict = None, threshold: float = 0.001) -> bool:
        """检测滑动

        Parameters
        ----------
        prev_positions : dict, optional
            上一帧的接触位置
        threshold : float
            滑动检测阈值 (米)

        Returns
        -------
        bool
            如果检测到滑动则返回 True
        """
        if prev_positions is None:
            return False

        # 获取当前接触位置
        finger_info = self.get_finger_contact_info()
        current_positions = {
            'left': finger_info['left']['position'],
            'right': finger_info['right']['position'],
        }

        # 检查位置变化
        for side in ['left', 'right']:
            if side in prev_positions:
                prev_pos = prev_positions[side]
                curr_pos = current_positions[side]
                displacement = np.linalg.norm(curr_pos - prev_pos)
                if displacement > threshold:
                    return True

        return False

    def get_contact_summary(self) -> dict:
        """获取接触状态摘要

        Returns
        -------
        dict
            包含接触检测、力、滑动等信息的摘要
        """
        finger_info = self.get_finger_contact_info()

        # 计算总接触力
        total_finger_force = finger_info['left']['total_force'] + finger_info['right']['total_force']

        # 检测是否稳定抓取 (两侧都有接触)
        stable_grasp = (finger_info['left']['total_force'] > 0 and
                        finger_info['right']['total_force'] > 0)

        return {
            'contact_detected': self.detect_contact(),
            'finger_forces': (finger_info['left']['total_force'], finger_info['right']['total_force']),
            'finger_forces_detail': (finger_info['left']['forces'], finger_info['right']['forces']),
            'total_finger_force': total_finger_force,
            'stable_grasp': stable_grasp,
            'finger_positions': (
                finger_info['left']['center_position'],
                finger_info['right']['center_position']
            ),
        }
