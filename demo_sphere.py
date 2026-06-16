"""小球抓取演示

演示球体的抓取过程
"""

import numpy as np
import time
import mujoco
import mujoco.viewer
import os


def demo_sphere():
    """演示球体抓取"""
    print("=" * 60)
    print("球体抓取演示")
    print("=" * 60)

    # 加载场景
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 获取物体 geom ID
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')

    # 设置为球体
    model.geom_type[geom_id] = mujoco.mjtGeom.mjGEOM_SPHERE
    model.geom_size[geom_id] = np.array([0.015, 0.0, 0.0])  # 直径 3cm
    model.geom_rgba[geom_id] = np.array([0.3, 0.7, 0.9, 0.9])  # 蓝色
    model.body_mass[body_id] = 0.1

    # 设置物体位置（直接在地面上）
    qpos_addr = model.jnt_qposadr[joint_id]
    data.qpos[qpos_addr] = 0.6  # x
    data.qpos[qpos_addr + 1] = 0.0  # y
    data.qpos[qpos_addr + 2] = 0.015  # z（球体半径）
    data.qpos[qpos_addr + 3] = 1.0  # qw
    data.qpos[qpos_addr + 4] = 0.0  # qx
    data.qpos[qpos_addr + 5] = 0.0  # qy
    data.qpos[qpos_addr + 6] = 0.0  # qz

    # 设置速度为0
    dof_addr = model.jnt_dofadr[joint_id]
    data.qvel[dof_addr:dof_addr+6] = np.zeros(6)

    # 启动 viewer
    viewer = mujoco.viewer.launch_passive(model, data)

    # 设置相机
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.5, 0.0, 0.1]
    viewer.cam.distance = 0.8
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -30

    print("球体已加载")
    print("  类型: sphere")
    print("  直径: 3cm")
    print("  颜色: 蓝色")
    print("  位置: (0.6, 0.0, 0.015)")
    print()
    print("观察中... (5秒)")
    time.sleep(5.0)

    print("\n演示完成!")
    viewer.close()


if __name__ == "__main__":
    demo_sphere()
