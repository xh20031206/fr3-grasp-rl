# FR3 Rope Grasp — MuJoCo 仿真

基于 MuJoCo 的 Franka Research 3 (FR3) 机器人绳索抓取仿真项目。包含完整的 FR3 臂 + Franka Hand 并指夹爪模型，实现了从 IK 求解、夹爪控制到完整抓取流程的端到端仿真。

<p float="left">
  <img src="fr3v2.png" width="400">
</p>

## 环境要求

- Python 3.8+
- MuJoCo 3.1.3+

## 安装

```bash
pip install -r requirements.txt
```

## 使用

### 绳索抓取演示（主程序）

```bash
python rope_grasp_demo.py
```

| 按键 | 功能 |
|------|------|
| `space` | 开始抓取任务 |
| `q` | 退出 |

抓取流程 6 步：打开夹爪 → 移动到绳索上方 → 下降 → 关闭夹爪 → 抬起绳索 → 侧移释放

### 基础夹爪示例

```bash
python simulate_fr3.py
```

| 按键 | 功能 |
|------|------|
| `g` | 切换夹爪开/合 |
| `q` | 退出 |

## 项目结构

```
├── fr3v2.xml              # FR3 机器人 + Franka Hand MJCF 模型
├── scene.xml              # 仿真场景（地板、方块、40 段绳索）
├── assets/                # 网格文件（OBJ/STL）
├── ik_solver.py           # IK 求解器（Jacobian 阻尼最小二乘法）
├── grasp_controller.py    # 夹爪控制 + 绳索抓取约束管理
├── task_planner.py        # 任务规划器（抓取流程编排）
├── rope_grasp_demo.py     # 主程序（交互式抓取演示）
├── simulate_fr3.py        # 基础夹爪示例
├── tests/                 # 单元测试
├── requirements.txt
├── LICENSE                # Apache-2.0
└── CHANGELOG.md
```

## 核心模块

| 模块 | 功能 |
|------|------|
| `IKSolver` | 基于 Jacobian 的阻尼最小二乘 IK 求解，支持关节限位裁剪和轨迹插值 |
| `GraspController` | 夹爪开合控制、绳索抓取点计算、抓取约束创建/移除 |
| `TaskPlanner` | 编排完整抓取流程：接近 → 下降 → 抓取 → 抬起 → 移动 → 释放 |

## 夹爪设计

Franka Hand 并指夹爪的关键配置：

- **关节类型**：两个滑动关节（`finger_joint1`、`finger_joint2`），沿 Y 轴，行程 0~4cm
- **驱动方式**：两个独立 position 驱动器，对称控制（`ctrl[7]`、`ctrl[8]` 设相同目标值）
- **同步保证**：物理层面天然对称 — 两指从同一位置出发，相同目标值 → 同步运动

### 驱动器参数

| 参数 | 值 | 说明 |
|------|-----|------|
| kp | 100 | 位置增益 |
| kv | 10 | 速度增益 |
| 关节范围 | [0, 0.04] m | 滑动行程 |

### 接触配置

- 手掌与手指之间排除接触（避免自碰撞干扰）
- 手指碰撞体保留软接触参数（`solref="0.01 1"`），可用于抓取物体

## 测试

```bash
python -m pytest tests/ -v
```

## 模型来源

基于 [Franka Robotics](https://franka.de) 官方 URDF 描述转换而来，参考 [franka_description](https://github.com/frankaemika/franka_description) v1.0.1。

## License

[Apache-2.0](LICENSE)
