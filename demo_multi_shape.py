"""多形状物体可视化演示

展示每种形状的物体，暂停观察
"""

import numpy as np
import time
import mujoco
import mujoco.viewer
import os


def demo_shapes():
    """演示所有可夹取的形状"""
    print("=" * 60)
    print("多形状物体可视化演示")
    print("=" * 60)

    # 加载场景
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 获取物体 geom ID
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')

    # 形状配置（只包含可夹取的形状，宽度 2-4cm）
    shapes = {
        'cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.02, 0.02, 0.02]),  # 4cm x 4cm x 4cm
            'color': np.array([0.9, 0.3, 0.3, 0.9]),  # 红色
            'mass': 0.1,
            'height': 0.02,
            'graspable': True,
        },
        'sphere': {
            'type': mujoco.mjtGeom.mjGEOM_SPHERE,
            'size': np.array([0.015, 0.0, 0.0]),  # 直径 3cm
            'color': np.array([0.3, 0.7, 0.9, 0.9]),  # 蓝色
            'mass': 0.1,
            'height': 0.015,
            'graspable': True,
        },
        'cylinder': {
            'type': mujoco.mjtGeom.mjGEOM_CYLINDER,
            'size': np.array([0.015, 0.02, 0.0]),  # 直径 3cm，高 4cm
            'color': np.array([0.3, 0.9, 0.5, 0.9]),  # 绿色
            'mass': 0.1,
            'height': 0.02,
            'graspable': True,
        },
        'small_cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.01, 0.01, 0.01]),  # 2cm x 2cm x 2cm
            'color': np.array([0.9, 0.9, 0.3, 0.9]),  # 黄色
            'mass': 0.05,
            'height': 0.01,
            'graspable': True,
        },
        'large_cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.02, 0.02, 0.02]),  # 4cm x 4cm x 4cm
            'color': np.array([0.7, 0.3, 0.9, 0.9]),  # 紫色
            'mass': 0.15,
            'height': 0.02,
            'graspable': True,
        },
        'rectangular': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.02, 0.015, 0.015]),  # 4cm x 3cm x 3cm
            'color': np.array([0.9, 0.5, 0.2, 0.9]),  # 橙色
            'mass': 0.1,
            'height': 0.015,
            'graspable': True,
        },
        'ellipsoid': {
            'type': mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            'size': np.array([0.02, 0.015, 0.015]),  # 4cm x 3cm x 3cm
            'color': np.array([0.2, 0.8, 0.8, 0.9]),  # 青色
            'mass': 0.1,
            'height': 0.015,
            'graspable': True,
        },
    }

    # 启动 viewer
    viewer = mujoco.viewer.launch_passive(model, data)

    # 设置相机
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.5, 0.0, 0.1]
    viewer.cam.distance = 0.8
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -30

    # 演示每种形状
    for shape_name, config in shapes.items():
        print(f"\n{'='*60}")
        print(f"形状: {shape_name}")
        print(f"  类型: {config['type']}")
        print(f"  尺寸: {config['size']}")
        print(f"  可夹取: {'✓' if config['graspable'] else '✗'}")
        print(f"{'='*60}")

        # 设置物体位置（直接在地面上，速度为0防止滚动）
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
        qpos_addr = model.jnt_qposadr[joint_id]
        data.qpos[qpos_addr] = 0.6  # x
        data.qpos[qpos_addr + 1] = 0.0  # y
        data.qpos[qpos_addr + 2] = config['height']  # z
        data.qpos[qpos_addr + 3] = 1.0  # qw
        data.qpos[qpos_addr + 4] = 0.0  # qx
        data.qpos[qpos_addr + 5] = 0.0  # qy
        data.qpos[qpos_addr + 6] = 0.0  # qz

        # 设置速度为0（防止滚动）
        dof_addr = model.jnt_dofadr[joint_id]
        data.qvel[dof_addr:dof_addr+6] = np.zeros(6)

        # 设置形状
        model.geom_type[geom_id] = config['type']
        model.geom_size[geom_id] = config['size']
        model.geom_rgba[geom_id] = config['color']
        model.body_mass[body_id] = config['mass']

        # 更新并仿真几步让物体稳定
        mujoco.mj_forward(model, data)
        for _ in range(10):
            mujoco.mj_step(model, data)
        viewer.sync()

        # 暂停3秒观察
        print(f"  观察中... (3秒)")
        time.sleep(3.0)

    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)

    viewer.close()


def demo_all_shapes():
    """演示所有形状（包括不可夹取的）"""
    print("=" * 60)
    print("多形状物体可视化演示（所有形状）")
    print("=" * 60)

    # 加载场景
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 获取物体 geom ID
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')

    # 所有形状配置（宽度 2-4cm，太大的标记为不可夹取）
    shapes = {
        'cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.02, 0.02, 0.02]),  # 4cm x 4cm x 4cm
            'color': np.array([0.9, 0.3, 0.3, 0.9]),  # 红色
            'mass': 0.1,
            'height': 0.02,
            'graspable': True,
        },
        'sphere': {
            'type': mujoco.mjtGeom.mjGEOM_SPHERE,
            'size': np.array([0.015, 0.0, 0.0]),  # 直径 3cm
            'color': np.array([0.3, 0.7, 0.9, 0.9]),  # 蓝色
            'mass': 0.1,
            'height': 0.015,
            'graspable': True,
        },
        'cylinder': {
            'type': mujoco.mjtGeom.mjGEOM_CYLINDER,
            'size': np.array([0.015, 0.02, 0.0]),  # 直径 3cm，高 4cm
            'color': np.array([0.3, 0.9, 0.5, 0.9]),  # 绿色
            'mass': 0.1,
            'height': 0.02,
            'graspable': True,
        },
        'small_cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.01, 0.01, 0.01]),  # 2cm x 2cm x 2cm
            'color': np.array([0.9, 0.9, 0.3, 0.9]),  # 黄色
            'mass': 0.05,
            'height': 0.01,
            'graspable': True,
        },
        'large_cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.02, 0.02, 0.02]),  # 4cm x 4cm x 4cm
            'color': np.array([0.7, 0.3, 0.9, 0.9]),  # 紫色
            'mass': 0.15,
            'height': 0.02,
            'graspable': True,
        },
        'rectangular': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.02, 0.015, 0.015]),  # 4cm x 3cm x 3cm
            'color': np.array([0.9, 0.5, 0.2, 0.9]),  # 橙色
            'mass': 0.1,
            'height': 0.015,
            'graspable': True,
        },
        'ellipsoid': {
            'type': mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            'size': np.array([0.02, 0.015, 0.015]),  # 4cm x 3cm x 3cm
            'color': np.array([0.2, 0.8, 0.8, 0.9]),  # 青色
            'mass': 0.1,
            'height': 0.015,
            'graspable': True,
        },
        'very_large_cube': {
            'type': mujoco.mjtGeom.mjGEOM_BOX,
            'size': np.array([0.03, 0.03, 0.03]),  # 6cm x 6cm x 6cm
            'color': np.array([0.5, 0.5, 0.5, 0.9]),  # 灰色
            'mass': 0.5,
            'height': 0.03,
            'graspable': False,  # 太大，无法夹住
        },
    }

    # 启动 viewer
    viewer = mujoco.viewer.launch_passive(model, data)

    # 设置相机
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.5, 0.0, 0.1]
    viewer.cam.distance = 0.8
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -30

    # 演示每种形状
    for shape_name, config in shapes.items():
        print(f"\n{'='*60}")
        print(f"形状: {shape_name}")
        print(f"  类型: {config['type']}")
        print(f"  尺寸: {config['size']}")
        print(f"  可夹取: {'✓' if config['graspable'] else '✗'}")
        print(f"{'='*60}")

        # 设置物体位置（直接在地面上，速度为0防止滚动）
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
        qpos_addr = model.jnt_qposadr[joint_id]
        data.qpos[qpos_addr] = 0.6  # x
        data.qpos[qpos_addr + 1] = 0.0  # y
        data.qpos[qpos_addr + 2] = config['height']  # z
        data.qpos[qpos_addr + 3] = 1.0  # qw
        data.qpos[qpos_addr + 4] = 0.0  # qx
        data.qpos[qpos_addr + 5] = 0.0  # qy
        data.qpos[qpos_addr + 6] = 0.0  # qz

        # 设置速度为0（防止滚动）
        dof_addr = model.jnt_dofadr[joint_id]
        data.qvel[dof_addr:dof_addr+6] = np.zeros(6)

        # 设置形状
        model.geom_type[geom_id] = config['type']
        model.geom_size[geom_id] = config['size']
        model.geom_rgba[geom_id] = config['color']
        model.body_mass[body_id] = config['mass']

        # 更新并仿真几步让物体稳定
        mujoco.mj_forward(model, data)
        for _ in range(10):
            mujoco.mj_step(model, data)
        viewer.sync()

        # 暂停3秒观察
        print(f"  观察中... (3秒)")
        time.sleep(3.0)

    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)

    viewer.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        # 演示所有形状（包括不可夹取的）
        demo_all_shapes()
    else:
        # 只演示可夹取的形状
        demo_shapes()
