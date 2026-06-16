# 柔性物体抓取强化学习训练环境

## 项目概述

本项目基于MuJoCo仿真环境，构建了一套**纯触觉感知**的强化学习训练框架，实现对不同刚度、摩擦、尺寸物体的稳定抓取。

### 核心特点

- **纯触觉感知**：仅依赖夹爪触觉传感器，不使用物体状态信息
- **参数泛化**：支持刚度、摩擦、尺寸的随机化训练
- **趋势检测**：滑动窗口趋势分析，预防性检测滑落
- **自适应力矩**：根据异常状态动态调整抓取力矩
- **多形状兼容**：通过触觉压力自适应不同物体形状

---

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    MuJoCo 仿真环境                        │
├─────────────────────────────────────────────────────────┤
│  ┌──────────┐    ┌──────────┐    ┌──────────┐           │
│  │ 触觉传感器 │    │ 夹爪执行器 │    │ 物体模型  │           │
│  │ (10维)    │    │ (力矩控制) │    │ (可变参数) │           │
│  └─────┬────┘    └─────┬────┘    └──────────┘           │
│        │               │                                 │
│        ▼               ▼                                 │
│  ┌─────────────────────────────────────────┐            │
│  │           RL Agent (SAC)                 │            │
│  │  输入: 触觉信息(24维)                     │            │
│  │  输出: 力矩增量 [-1, 1]                   │            │
│  └─────────────────────────────────────────┘            │
│                        │                                 │
│                        ▼                                 │
│  ┌─────────────────────────────────────────┐            │
│  │         异常检测与自适应控制               │            │
│  │  - 趋势检测                              │            │
│  │  - 滑移抑制                              │            │
│  │  - 力矩自适应                            │            │
│  └─────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────┘
```

---

## 状态空间 (24维)

| 维度 | 内容 | 说明 |
|------|------|------|
| 1-10 | 触觉信息 | 左右手指各5个传感器点法向力 |
| 11-12 | 夹爪状态 | 手指间距 + 当前位置 |
| 13-14 | 当前力矩 | 左右手指力矩 |
| 15-24 | 触觉差分 | 前后帧触觉值变化率 |

**设计原则**：不包含物体状态信息，仅依赖触觉传感器，确保策略可泛化到未知物体。

---

## 动作空间 (1维)

```
action ∈ [-1, 1] → 力矩 ∈ [0.1, 1.0] × MAX_SAFE_TORQUE
```

- **直接力矩控制**：不通过kp间接控制，输出更稳定
- **最小力矩保证**：确保力矩不小于10%，防止滑落
- **异常时增强**：检测到异常时强制力矩≥50%

---

## 奖励函数

| 项目 | 条件 | 奖励 | 说明 |
|------|------|------|------|
| 首次接触 | 首次检测到接触力 | +1.0 | 鼓励接触 |
| 抓取成功 | 两指均有接触 | +10.0 | 一次性奖励 |
| 稳定夹持 | 持续抓取 | +0.3/步 (前50步) | 递减奖励 |
| 抬起奖励 | 物体抬起 | +1.0/步 | 持续奖励 |
| 高度奖励 | 物体高度 | +15.0×(h-0.02) | 鼓励抬起 |
| 异常惩罚 | 检测到异常 | -0.5/次 | 抑制滑落 |
| 掉落惩罚 | 物体掉落 | -10.0 | 严重惩罚 |
| 时间惩罚 | 每步 | -0.005 | 鼓励快速完成 |

---

## 滑落检测与抑制

### 趋势检测方法

采用**滑动窗口趋势分析**（窗口大小10步）：

1. **触觉力趋势**
   ```python
   force_trend = polyfit(t, sum(F_tactile), 1)
   # force_trend < -0.5 → 力持续下降 → 可能滑落
   ```

2. **指间距趋势**
   ```python
   gap_trend = polyfit(t, G_gap, 1)
   # gap_trend > 0.0001 → 间距持续增大 → 物体在滑出
   ```

3. **力矩变化率**
   ```python
   torque_changes = diff(torque_history)
   # |Δτ| > 50 N·m → 力矩突变 → 异常
   ```

4. **触觉信号梯度**
   ```python
   force_gradients = diff(sum(F_tactile))
   # std(∇F) > 2.0 → 高频振动 → 滑移
   ```

### 两种滑动类型检测

| 滑动类型 | 指间距变化 | 触觉变化 | 检测方法 |
|---------|-----------|---------|---------|
| **横向滑出** | 增大 | 接触点丢失 | 指间距趋势 |
| **平行滑动** | 不变 | 接触点移动 | 触觉中心移动 |

**平行滑动检测**（物体沿手指表面滑动）：

1. **CoP 压力中心检测**
   ```python
   # 计算触觉压力中心 (Center of Pressure)
   # z_i: 传感器竖直坐标, F_i: 法向力
   CoP_z = Σ(F_i · z_i) / Σ(F_i)
   
   # 滑落时，CoP_z 持续向下漂移
   # 上方传感器力减小，下方传感器力增大（重力倾覆力矩）
   ```

2. **触觉差分波动检测**
   ```python
   # 滑落时：微滑移、粘滑交替，高频抖动
   force_diff = current_forces - prev_forces
   if np.std(force_diff) > threshold:
       # 检测到高频波动，可能是滑移
       anomaly_detected = True
   ```

3. **切向力/法向力比值检测**（需要 force 传感器）
   ```python
   # 滑落时切向力急剧增大
   F_tang = sqrt(F_tang_x² + F_tang_z²)
   F_normal = sum(forces)
   ratio = F_tang / F_normal
   
   # 比值逼近摩擦极限 μ
   if ratio > 0.7 * friction_coefficient:
       # 明确的滑移前兆
       anomaly_detected = True
   ```

### 自动力矩调整

```python
if anomaly_detected and grasp_success:
    # 异常时强制使用较大力矩
    target_torque = max(target_torque, MAX_SAFE_TORQUE * 0.5)
    # 根据异常次数增加力矩
    anomaly_boost = min(0.3, anomaly_count * 0.005)
    target_torque = min(target_torque * (1 + anomaly_boost), MAX_SAFE_TORQUE)
```

---

## 训练流程

### 课程学习策略

| 阶段 | 模式 | 说明 | 模型路径 |
|------|------|------|----------|
| 1 | grasp | 刚性物体夹取 | stage1_grasp/ |
| 2 | grasp_lift | 刚性夹取+抬起 | stage2_grasp_lift/ |
| 3 | flexible_grasp | 柔性夹取(参数泛化) | stage3_flexible_grasp/ |
| 4 | flexible_grasp_lift | 柔性夹取+抬起 | stage4_flexible_grasp_lift/ |

### 参数随机化范围

| 参数 | 范围 | 单位 |
|------|------|------|
| 刚度 | 100 - 50,000 | N/m |
| 摩擦 | 0.5 - 3.0 | - |
| 尺寸(半边长) | 0.018 - 0.022 | m |

### 训练配置

- **算法**：SAC (Soft Actor-Critic)
- **并行环境**：10个
- **设备**：CUDA GPU
- **每阶段训练**：100,000 - 200,000步
- **评估频率**：每25,000步

---

## 文件结构

```
Fr3_touch/
├── cube_grasp_rl_env.py      # 主训练环境
├── multi_shape_grasp_env.py  # 多形状训练环境
├── object_manager.py         # 物体管理器
├── rl_agent.py               # RL代理 (SAC)
├── train.py                  # 训练脚本
├── grasp_controller.py       # 抓取控制器
├── ik_solver.py              # IK求解器
├── soft_cube.py              # 柔性立方体
├── tactile_sensor.py         # 触觉传感器
├── scene.xml                 # 场景文件
├── fr3v2.xml                 # 机器人模型
├── demo_multi_shape.py       # 多形状演示
├── test_stiffness_generalization.py  # 刚度泛化测试
├── docs/                     # 文档
│   ├── README.md             # 本文档
│   ├── report.tex            # LaTeX报告
│   └── slides.tex            # PPT演示
├── models/                   # 训练模型
│   ├── stage1_grasp/
│   ├── stage2_grasp_lift/
│   ├── stage3_flexible_grasp/
│   ├── stage4_flexible_grasp_lift/
│   └── stage5_multi_shape/
└── logs/                     # 训练日志
```

---

## 使用方法

### 训练命令

```powershell
# 阶段1: 刚性物体夹取训练
python train.py --mode grasp --timesteps 50000

# 阶段2: 刚性物体夹取+抬起训练
python train.py --mode grasp_lift --timesteps 100000 --model ./models/stage1_grasp/final_model

# 阶段3: 柔性物体夹取训练
python train.py --mode flexible_grasp --timesteps 100000 --model ./models/stage2_grasp_lift/final_model

# 阶段4: 柔性物体抓取+抬起训练（推荐）
python train.py --mode flexible_grasp_lift --timesteps 200000 --model ./models/stage3_flexible_grasp/final_model
```

### 评估命令

```powershell
# 评估模型
python train.py --mode evaluate --model ./models/stage4_flexible_grasp_lift/final_model --flexible

# 评估多形状
python train.py --mode evaluate_multi_shape --model ./models/stage5_multi_shape/final_model
```

### 可视化命令

```powershell
# 演示抓取
python -c "from cube_grasp_rl_env import CubeGraspRLEnv; from rl_agent import create_agent; env = CubeGraspRLEnv(render_mode='human', grasp_only=False, flexible=True); agent = create_agent(env, agent_type='basic'); agent.load('./models/stage4_flexible_grasp_lift/final_model'); obs, info = env.reset(); [env.step(agent.predict(obs)) for _ in range(300)]; env.close()"

# 演示多形状
python demo_multi_shape.py
```

---

## 实验结果

### 训练效果对比

| 阶段 | 平均奖励 | 成功率 | 异常次数 | 训练时间 |
|------|---------|--------|----------|----------|
| 1 (刚性夹取) | 39.0 | 100% | - | 1分15秒 |
| 2 (刚性抬起) | 53.0 | 100% | - | 2分20秒 |
| 3 (柔性夹取) | 53-64 | 100% | - | 2分18秒 |
| 4 (柔性抬起) | 1134.74 | 100% | 15.6次 | 4分57秒 |

### 泛化能力测试

| 刚度 (N/m) | 平均力矩 (N·m) | 成功率 | 异常次数 |
|------------|----------------|--------|----------|
| 2,967 | 33.5 | 100% | 11 |
| 6,291 | 33.5 | 100% | 11 |
| 9,402 | 20.8 | 100% | 312 |
| 11,080 | 7.3 | 100% | 165 |
| 29,902 | 6.6 | 100% | 333 |
| 49,734 | 5.8 | 100% | 218 |

### 关键发现

1. **低刚度物体**：需要更大的力矩（33 N·m）来稳定抓取
2. **高刚度物体**：可以用较小的力矩（5-7 N·m）抓取
3. **趋势检测**：能有效识别异常状态（平均15.6次/episode）
4. **自动力矩调整**：显著减少滑落

---

## 技术亮点

### 1. 纯触觉感知

- 24维触觉信息，包含力、力矩、差分
- 不依赖物体状态，可泛化到未知物体
- 通过触觉压力自适应不同形状

### 2. 趋势检测

- 滑动窗口线性拟合
- 预防性检测，而非事后惩罚
- 多维度异常识别

### 3. 自适应力矩

- 根据异常次数动态调整
- 渐进式增强
- 最大力矩限制

### 4. 课程学习

- 从简单到复杂
- 参数逐步随机化
- 稳定训练过程

---

## 依赖环境

- Python 3.10+
- MuJoCo 2.3+
- Stable-Baselines3
- Gymnasium
- NumPy
- PyTorch (CUDA)

---

## 参考文献

1. MuJoCo: https://mujoco.org/
2. Stable-Baselines3: https://stable-baselines3.readthedocs.io/
3. SAC Algorithm: https://arxiv.org/abs/1801.01290

---

## 许可证

本项目仅供学术研究使用。

---

## 联系方式

如有问题，请提交Issue或联系项目维护者。
