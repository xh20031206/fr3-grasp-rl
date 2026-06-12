# FR3 Cube Grasp — MuJoCo 仿真

基于 MuJoCo 的 Franka Research 3 (FR3) 机器人方块抓取仿真项目。包含完整的 FR3 臂 + Franka Hand 并指夹爪模型，实现了从 IK 求解、夹爪控制到完整抓取流程的端到端仿真。

## 环境要求

- Python 3.8+
- MuJoCo 3.1.3+

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python cube_grasp_demo.py
```

| 按键 | 功能 |
|------|------|
| `space` | 开始抓取任务 |
| `q` | 退出 |

抓取流程 6 步：打开夹爪 → 移动到方块上方 → 下降 → 关闭夹爪 → 抬起方块 → 侧移释放

## 项目结构

```
├── cube_grasp_demo.py     # 主程序（交互式抓取演示）
├── ik_solver.py           # IK 求解器（Jacobian 阻尼最小二乘法）
├── grasp_controller.py    # 夹爪控制 + 抓取状态检测
├── fr3v2.xml              # FR3 机器人 + Franka Hand MJCF 模型
├── scene.xml              # 仿真场景（地板、方块）
├── assets/                # 网格文件（OBJ/STL）
├── tests/                 # 单元测试
├── requirements.txt
└── LICENSE                # Apache-2.0
```

## 核心模块

| 模块 | 功能 |
|------|------|
| `IKSolver` | 基于 Jacobian 的阻尼最小二乘 IK 求解，支持关节限位裁剪和轨迹插值 |
| `GraspController` | 夹爪开合控制、方块抓取点计算、基于物理接触的抓取检测 |

## 夹爪设计

Franka Hand 并指夹爪的关键配置：

- **关节类型**：两个滑动关节（`finger_joint1`、`finger_joint2`），沿 Y 轴，行程 0~4cm
- **驱动方式**：两个独立 position 驱动器，对称控制（`ctrl[7]`、`ctrl[8]` 设相同目标值）
- **动态 kp**：打开时 kp=30（快速），关闭时 kp=800（温和），保持时 kp=8000（强力）

## 测试

```bash
python -m pytest tests/ -v
```

## 模型来源

基于 [Franka Robotics](https://franka.de) 官方 URDF 描述转换而来，参考 [franka_description](https://github.com/frankaemika/franka_description) v1.0.1。

## License

[Apache-2.0](LICENSE)
