# 柔性物体抓取强化学习训练环境

基于MuJoCo仿真环境，构建了一套**纯触觉感知**的强化学习训练框架，实现对不同刚度、摩擦、尺寸物体的稳定抓取。

## 核心特点

- **纯触觉感知**：仅依赖夹爪触觉传感器，不使用物体状态信息
- **参数泛化**：支持刚度、摩擦、尺寸的随机化训练
- **趋势检测**：滑动窗口趋势分析，预防性检测滑落
- **自适应力矩**：根据异常状态动态调整抓取力矩
- **多形状支持**：支持立方体、球体、圆柱体等多种形状（待训练验证）

## 环境要求

- Python 3.10+
- MuJoCo 2.3+
- Stable-Baselines3
- Gymnasium
- NumPy
- PyTorch (CUDA)

## 安装

```bash
pip install -r requirements.txt
```

## 项目结构

```
Fr3_touch/
├── cube_grasp_rl_env.py      # 主训练环境
├── multi_shape_grasp_env.py  # 多形状训练环境（待验证）
├── object_manager.py         # 物体管理器（待验证）
├── rl_agent.py               # RL代理 (SAC)
├── train.py                  # 训练脚本
├── grasp_controller.py       # 抓取控制器
├── ik_solver.py              # IK求解器
├── soft_cube.py              # 柔性立方体
├── tactile_sensor.py         # 触觉传感器
├── scene.xml                 # 场景文件
├── fr3v2.xml                 # 机器人模型
├── multi_object.xml          # 多形状物体定义（待验证）
├── demo_multi_shape.py       # 多形状演示（待验证）
├── demo_sphere.py            # 球体演示（待验证）
├── demo_sensors.py           # 传感器演示
├── docs/                     # 文档
├── models/                   # 训练模型
├── logs/                     # 训练日志
├── requirements.txt          # 依赖
├── LICENSE                   # 许可证
└── .gitignore                # git忽略
```

## 训练流程

### 阶段1: 刚性物体夹取
```bash
python train.py --mode grasp --timesteps 50000
```

### 阶段2: 刚性物体夹取+抬起
```bash
python train.py --mode grasp_lift --timesteps 100000 --model ./models/stage1_grasp/final_model
```

### 阶段3: 柔性物体夹取（参数泛化）
```bash
python train.py --mode flexible_grasp --timesteps 100000 --model ./models/stage2_grasp_lift/final_model
```

### 阶段4: 柔性物体抓取+抬起（推荐）
```bash
python train.py --mode flexible_grasp_lift --timesteps 200000 --model ./models/stage3_flexible_grasp/final_model
```

## 评估

```bash
python train.py --mode evaluate --model ./models/stage4_flexible_grasp_lift/final_model --flexible
```

## 可视化

```bash
# 传感器位置演示
python demo_sensors.py

# 多形状演示（待验证）
python demo_multi_shape.py

# 球体演示（待验证）
python demo_sphere.py
```

## 状态空间 (24维)

| 维度 | 内容 | 说明 |
|------|------|------|
| 1-10 | 触觉信息 | 左右手指各5个传感器点法向力 |
| 11-12 | 夹爪状态 | 手指间距 + 当前位置 |
| 13-14 | 当前力矩 | 左右手指力矩 |
| 15-24 | 触觉差分 | 前后帧触觉值变化率 |

## 动作空间 (1维)

- 力矩控制 [-1, 1]
- 直接力矩控制，不通过kp间接控制
- 最小力矩保证，防止滑落

## 奖励函数

| 项目 | 条件 | 奖励 |
|------|------|------|
| 首次接触 | 首次检测到接触力 | +1.0 |
| 抓取成功 | 两指均有接触 | +10.0 |
| 稳定夹持 | 持续抓取 | +0.3/步 |
| 抬起奖励 | 物体抬起 | +1.0/步 |
| 异常惩罚 | 检测到异常 | -0.5/次 |
| 掉落惩罚 | 物体掉落 | -10.0 |

## 滑落检测

采用**滑动窗口趋势分析**（窗口大小10步）：

1. **触觉力趋势**：力持续下降 → 可能滑落
2. **指间距趋势**：间距持续增大 → 物体在滑出
3. **力矩变化率**：突然大幅变化 → 异常
4. **触觉信号梯度**：高频振动 → 滑移
5. **CoP压力中心**：触觉中心下移 → 平行滑动

## 参数随机化

| 参数 | 范围 | 单位 |
|------|------|------|
| 刚度 | 100 - 50,000 | N/m |
| 摩擦 | 0.5 - 3.0 | - |
| 尺寸(半边长) | 0.018 - 0.022 | m |

**注**：当前训练仅针对立方体进行参数泛化，多形状泛化（球体、圆柱体等）尚未经过训练验证。

## 许可证

本项目仅供学术研究使用。

## 参考文献

- [MuJoCo](https://mujoco.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [SAC Algorithm](https://arxiv.org/abs/1801.01290)
