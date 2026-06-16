"""物体管理器 - 支持多形状物体随机化

支持的物体形状：
- cube: 立方体 (0.02m)
- sphere: 球体 (r=0.02m)
- cylinder: 圆柱体 (r=0.02m, h=0.02m)
- small_cube: 小立方体 (0.015m)
- large_cube: 大立方体 (0.025m)
- rectangular: 长方体 (0.03x0.02x0.02m)
- ellipsoid: 椭球体 (0.025x0.02x0.02m)
"""

import numpy as np
import mujoco


class ObjectManager:
    """管理多种物体形状"""

    # 夹爪参数
    GRIPPER_MAX_GAP = 0.04  # 夹爪最大开口 4cm
    GRIPPER_FINGER_WIDTH = 0.01  # 手指宽度 1cm

    # 物体形状配置
    # 尺寸范围：宽度 2-4cm，确保夹爪能夹住
    # max_dimension: 物体最大尺寸（用于判断是否能被夹住）
    # graspable: 是否能被夹爪夹住
    SHAPES = {
        'cube': {
            'type': 'box',
            'size': np.array([0.02, 0.02, 0.02]),  # 4cm x 4cm x 4cm
            'mass': 0.1,
            'inertia': np.array([2.67e-5, 2.67e-5, 2.67e-5]),
            'height_offset': 0.02,
            'max_dimension': 0.04,  # 宽度 4cm
            'graspable': True,
            'color': np.array([0.9, 0.3, 0.3, 0.9]),  # 红色
        },
        'sphere': {
            'type': 'sphere',
            'size': np.array([0.015, 0.0, 0.0]),  # 直径 3cm
            'mass': 0.1,
            'inertia': np.array([1.5e-5, 1.5e-5, 1.5e-5]),
            'height_offset': 0.015,
            'max_dimension': 0.03,  # 直径 3cm
            'graspable': True,
            'color': np.array([0.3, 0.7, 0.9, 0.9]),  # 蓝色
        },
        'cylinder': {
            'type': 'cylinder',
            'size': np.array([0.015, 0.02, 0.0]),  # 直径 3cm，高 4cm
            'mass': 0.1,
            'inertia': np.array([1.5e-5, 1.5e-5, 1.5e-5]),
            'height_offset': 0.02,
            'max_dimension': 0.03,  # 直径 3cm
            'graspable': True,
            'color': np.array([0.3, 0.9, 0.5, 0.9]),  # 绿色
        },
        'small_cube': {
            'type': 'box',
            'size': np.array([0.01, 0.01, 0.01]),  # 2cm x 2cm x 2cm
            'mass': 0.05,
            'inertia': np.array([5.0e-6, 5.0e-6, 5.0e-6]),
            'height_offset': 0.01,
            'max_dimension': 0.02,  # 宽度 2cm
            'graspable': True,
            'color': np.array([0.9, 0.9, 0.3, 0.9]),  # 黄色
        },
        'large_cube': {
            'type': 'box',
            'size': np.array([0.02, 0.02, 0.02]),  # 4cm x 4cm x 4cm
            'mass': 0.15,
            'inertia': np.array([2.67e-5, 2.67e-5, 2.67e-5]),
            'height_offset': 0.02,
            'max_dimension': 0.04,  # 宽度 4cm
            'graspable': True,
            'color': np.array([0.7, 0.3, 0.9, 0.9]),  # 紫色
        },
        'rectangular': {
            'type': 'box',
            'size': np.array([0.02, 0.015, 0.015]),  # 4cm x 3cm x 3cm
            'mass': 0.1,
            'inertia': np.array([2.0e-5, 1.5e-5, 1.5e-5]),
            'height_offset': 0.015,
            'max_dimension': 0.04,  # 长度 4cm
            'graspable': True,
            'color': np.array([0.9, 0.5, 0.2, 0.9]),  # 橙色
        },
        'ellipsoid': {
            'type': 'ellipsoid',
            'size': np.array([0.02, 0.015, 0.015]),  # 4cm x 3cm x 3cm
            'mass': 0.1,
            'inertia': np.array([2.0e-5, 1.5e-5, 1.5e-5]),
            'height_offset': 0.015,
            'max_dimension': 0.04,  # 长轴 4cm
            'graspable': True,
            'color': np.array([0.2, 0.8, 0.8, 0.9]),  # 青色
        },
    }

    def __init__(self, model, data, verbose=True):
        """初始化物体管理器

        Parameters
        ----------
        model : mujoco.MjModel
            MuJoCo 模型
        data : mujoco.MjData
            MuJoCo 数据
        verbose : bool
            是否打印信息
        """
        self.model = model
        self.data = data
        self.verbose = verbose

        # 获取物体 geom ID
        self._geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom'
        )
        if self._geom_id < 0:
            raise ValueError("物体 geom 'cube_geom' 未找到")

        # 获取物体 body ID
        self._body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, 'cube'
        )
        if self._body_id < 0:
            raise ValueError("物体 body 'cube' 未找到")

        # 获取物体 joint ID
        self._joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free'
        )
        if self._joint_id < 0:
            raise ValueError("物体 joint 'cube_free' 未找到")

        # 当前形状
        self._current_shape = 'cube'

        if self.verbose:
            print(f"物体管理器初始化完成")
            print(f"  支持的形状: {list(self.SHAPES.keys())}")

    def get_current_shape(self) -> str:
        """获取当前物体形状"""
        return self._current_shape

    def get_shape_config(self, shape_name: str = None) -> dict:
        """获取形状配置"""
        if shape_name is None:
            shape_name = self._current_shape
        return self.SHAPES.get(shape_name, self.SHAPES['cube'])

    def is_graspable(self, shape_name: str = None) -> bool:
        """检查物体是否可以被夹爪夹住"""
        if shape_name is None:
            shape_name = self._current_shape
        config = self.SHAPES.get(shape_name, self.SHAPES['cube'])
        return config.get('graspable', True)

    def get_graspable_shapes(self) -> list:
        """获取所有可夹取的形状列表"""
        return [name for name, config in self.SHAPES.items() if config.get('graspable', True)]

    def get_all_shapes(self) -> list:
        """获取所有形状列表"""
        return list(self.SHAPES.keys())

    def get_max_dimension(self, shape_name: str = None) -> float:
        """获取物体最大尺寸"""
        if shape_name is None:
            shape_name = self._current_shape
        config = self.SHAPES.get(shape_name, self.SHAPES['cube'])
        return config.get('max_dimension', 0.04)

    def can_gripper_grasp(self, shape_name: str = None) -> bool:
        """检查夹爪是否能夹住该物体

        判断标准：物体最大尺寸 < 夹爪最大开口
        """
        max_dim = self.get_max_dimension(shape_name)
        return max_dim < self.GRIPPER_MAX_GAP

    def set_shape(self, shape_name: str):
        """设置物体形状

        Parameters
        ----------
        shape_name : str
            形状名称，可选值：cube, sphere, cylinder, small_cube, large_cube, rectangular, ellipsoid
        """
        if shape_name not in self.SHAPES:
            raise ValueError(f"未知形状: {shape_name}，可选: {list(self.SHAPES.keys())}")

        config = self.SHAPES[shape_name]

        # 设置 geom 类型
        geom_type_map = {
            'box': mujoco.mjtGeom.mjGEOM_BOX,
            'sphere': mujoco.mjtGeom.mjGEOM_SPHERE,
            'cylinder': mujoco.mjtGeom.mjGEOM_CYLINDER,
            'ellipsoid': mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        }
        self.model.geom_type[self._geom_id] = geom_type_map.get(
            config['type'], mujoco.mjtGeom.mjGEOM_BOX
        )

        # 设置 geom 尺寸
        self.model.geom_size[self._geom_id] = config['size']

        # 设置质量
        self.model.body_mass[self._body_id] = config['mass']

        # 设置惯性
        self.model.body_inertia[self._body_id] = config['inertia']

        # 设置颜色
        self.model.geom_rgba[self._geom_id] = config['color']

        self._current_shape = shape_name

        # 更新前向运动学
        mujoco.mj_forward(self.model, self.data)

        if self.verbose:
            print(f"物体形状已切换: {shape_name}")
            print(f"  类型: {config['type']}")
            print(f"  尺寸: {config['size']}")
            print(f"  质量: {config['mass']} kg")

    def randomize_shape(self) -> str:
        """随机选择物体形状

        Returns
        -------
        str
            选择的形状名称
        """
        shape_name = np.random.choice(list(self.SHAPES.keys()))
        self.set_shape(shape_name)
        return shape_name

    def get_height_offset(self, shape_name: str = None) -> float:
        """获取物体高度偏移（用于抓取位置计算）

        Parameters
        ----------
        shape_name : str
            形状名称，None 则使用当前形状

        Returns
        -------
        float
            高度偏移量
        """
        if shape_name is None:
            shape_name = self._current_shape
        return self.SHAPES[shape_name]['height_offset']

    def get_object_position(self) -> np.ndarray:
        """获取物体位置"""
        qpos_addr = self.model.jnt_qposadr[self._joint_id]
        return self.data.qpos[qpos_addr:qpos_addr+3].copy()

    def set_object_position(self, pos: np.ndarray):
        """设置物体位置"""
        qpos_addr = self.model.jnt_qposadr[self._joint_id]
        self.data.qpos[qpos_addr:qpos_addr+3] = pos

    def place_object_on_ground(self, shape_name: str = None):
        """将物体稳定放置在地面上

        解决问题：
        1. 物体从空中下落会滚动
        2. 圆形物体（球体、圆柱体）容易滚动
        3. 下落冲击导致物体移位

        解决方案：
        1. 直接设置物体在地面上（不从空中下落）
        2. 设置初始速度为0
        3. 等待物理仿真稳定
        """
        if shape_name is None:
            shape_name = self._current_shape

        config = self.SHAPES[shape_name]
        qpos_addr = self.model.jnt_qposadr[self._joint_id]

        # 设置物体位置（直接在地面上）
        pos = np.array([0.6, 0.0, config['height_offset']])
        self.data.qpos[qpos_addr:qpos_addr+3] = pos

        # 设置物体姿态（单位四元数，无旋转）
        self.data.qpos[qpos_addr+3:qpos_addr+7] = np.array([1.0, 0.0, 0.0, 0.0])

        # 设置线速度为0
        dof_addr = self.model.jnt_dofadr[self._joint_id]
        self.data.qvel[dof_addr:dof_addr+3] = np.zeros(3)

        # 设置角速度为0
        self.data.qvel[dof_addr+3:dof_addr+6] = np.zeros(3)

    def get_object_quaternion(self) -> np.ndarray:
        """获取物体四元数"""
        qpos_addr = self.model.jnt_qposadr[self._joint_id]
        return self.data.qpos[qpos_addr+3:qpos_addr+7].copy()

    def set_object_quaternion(self, quat: np.ndarray):
        """设置物体四元数"""
        qpos_addr = self.model.jnt_qposadr[self._joint_id]
        self.data.qpos[qpos_addr+3:qpos_addr+7] = quat

    def get_random_position(self, x_range=(0.55, 0.65), y_range=(-0.05, 0.05)) -> np.ndarray:
        """获取随机位置（用于物体位置随机化）

        Parameters
        ----------
        x_range : tuple
            x 范围
        y_range : tuple
            y 范围

        Returns
        -------
        np.ndarray
            随机位置 [x, y, z]
        """
        x = np.random.uniform(*x_range)
        y = np.random.uniform(*y_range)
        z = self.get_height_offset()
        return np.array([x, y, z])

    def print_supported_shapes(self):
        """打印支持的物体形状"""
        print("\n支持的物体形状:")
        print("-" * 60)
        for name, config in self.SHAPES.items():
            print(f"  {name:15} | 类型: {config['type']:10} | 尺寸: {config['size']} | 质量: {config['mass']} kg")
        print("-" * 60)


# 测试代码
if __name__ == "__main__":
    print("物体管理器测试")
    print("=" * 60)

    # 打印支持的形状
    print("\n支持的形状:")
    for name, config in ObjectManager.SHAPES.items():
        print(f"  {name}: {config}")

    print("\n测试完成!")
