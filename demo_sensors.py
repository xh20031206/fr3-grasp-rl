"""触觉传感器位置可视化

在仿真环境中显示五个右侧传感器的位置
"""

import numpy as np
import time
import mujoco
import mujoco.viewer
import os


def demo_sensors():
    """演示触觉传感器位置"""
    print("=" * 60)
    print("触觉传感器位置可视化")
    print("=" * 60)

    # 加载场景
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 前向运动学
    mujoco.mj_forward(model, data)

    # 获取右侧传感器位置
    sensor_names = [
        "right_touch_center",
        "right_touch_top",
        "right_touch_bottom",
        "right_touch_left",
        "right_touch_right"
    ]

    sensor_positions = []
    for name in sensor_names:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        pos = data.site_xpos[site_id].copy()
        sensor_positions.append(pos)
        print(f"{name}: {pos}")

    # 启动 viewer
    viewer = mujoco.viewer.launch_passive(model, data)

    # 设置相机
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.5, 0.0, 0.1]
    viewer.cam.distance = 0.8
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -30

    # 添加调试标记：5个传感器位置
    viewer.user_scn.ngeom = 5

    # 不同颜色
    colors = [
        np.array([1.0, 0.0, 0.0, 1.0]),  # 红色 - center
        np.array([0.0, 1.0, 0.0, 1.0]),  # 绿色 - top
        np.array([0.0, 0.0, 1.0, 1.0]),  # 蓝色 - bottom
        np.array([1.0, 1.0, 0.0, 1.0]),  # 黄色 - left
        np.array([1.0, 0.0, 1.0, 1.0]),  # 紫色 - right
    ]

    # 初始化标记
    for i, (pos, color) in enumerate(zip(sensor_positions, colors)):
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[i],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.003, 0.0, 0.0]),  # 小球半径3mm
            pos=pos,
            mat=np.eye(3).flatten(),
            rgba=color,
        )

    print("\n传感器位置标记已添加:")
    print("  红色: center (中心)")
    print("  绿色: top (上方)")
    print("  蓝色: bottom (下方)")
    print("  黄色: left (左侧)")
    print("  紫色: right (右侧)")
    print("\n观察中... (10秒)")
    time.sleep(100.0)

    print("\n演示完成!")
    viewer.close()


if __name__ == "__main__":
    demo_sensors()
