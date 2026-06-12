# 力控物理抓取设计方案

**日期**: 2026-06-09
**目标**: 将 FR3 夹爪从位置控制改为力控制，实现绳子靠真实物理接触力被夹住和移动

## 背景

当前抓取实现存在两个问题：

1. **夹爪控制**：使用 `position` 执行器，通过设置目标位置控制开合，不是真正的力控
2. **绳子移动**：`update_grasp()` 直接修改绳子 `qpos`，绕过物理引擎，绳子不是被"夹住"的而是被"传送"的

## 设计方案

### 1. XML 模型修改 (`fr3v2.xml`)

将夹爪执行器从 `position` 改为 `general`（力控制）：

```xml
<!-- 当前：位置控制 -->
<position name="finger_actuator1" joint="finger_joint1" kp="100" kv="10"/>
<position name="finger_actuator2" joint="finger_joint2" kp="100" kv="10"/>

<!-- 改为：力控制 -->
<general name="finger_actuator1" joint="finger_joint1" forcerange="-20 20"/>
<general name="finger_actuator2" joint="finger_joint2" forcerange="-20 20"/>
```

参数说明：
- `forcerange="-20 20"`：最大力 ±20N，大力确保夹住绳子
- `ctrl > 0`：手指向内合拢（正方向）
- `ctrl < 0`：手指向外打开（负方向）
- `ctrl = 0`：无力矩，手指自由

不添加触觉传感器，优先保证物理真实性。

### 2. GraspController 修改 (`grasp_controller.py`)

删除所有虚拟约束逻辑，改为纯力控：

| 方法 | 当前实现 | 新实现 |
|------|---------|--------|
| `open_gripper()` | `ctrl = 0.04`（位置目标） | `ctrl = -20`（向外推的力） |
| `close_gripper()` | `ctrl = 0.0`（位置目标） | `ctrl = 20`（向内夹的力） |
| `create_grasp_constraint()` | 记录偏移量 | **删除** |
| `update_grasp()` | 直接改绳子 qpos | **删除** |
| `remove_grasp_constraint()` | 清除状态 | **删除** |
| `check_grasp_success()` | 检查 ctrl 值 + 距离 | 检查绳子是否在夹爪之间（基于位置） |

删除的属性：
- `is_grasped`
- `_grasp_segment_idx`
- `_grasp_offset`

### 3. 主程序修改 (`rope_grasp_demo.py`)

- **删除** `move_with_grasp_update()` 函数
- **所有运动统一用** `apply_trajectory()`（包括抬起和侧移）
- **夹爪开合流程**：
  1. 设置 `ctrl` 为力值
  2. 运行多个 `mj_step` 让物理引擎驱动手指
  3. 手指在力的作用下合拢，通过接触力夹住绳子
- **等待夹合**：运行足够多的物理步（如 200 步），让手指完成合拢

### 4. 物理参数调优（如需要）

如果绳子夹不住或容易滑落，可能需要调整：
- 绳索摩擦系数（当前 `friction="0.6 0.01 0.01"`）
- 手指碰撞体摩擦系数
- `forcerange` 上限
- 绳索接触参数（`solref`、`solimp`）

## 改动范围

| 文件 | 改动类型 |
|------|---------|
| `fr3v2.xml` | 修改执行器类型 |
| `grasp_controller.py` | 重写夹爪控制逻辑，删除虚拟约束 |
| `rope_grasp_demo.py` | 删除 `move_with_grasp_update`，统一运动逻辑 |
| `tests/test_grasp_controller.py` | 更新测试用例 |
| `tests/test_task_planner.py` | 更新测试用例 |
| `CHANGELOG.md` | 记录变更 |

## 验证方式

运行 `python rope_grasp_demo.py`，按空格键执行抓取任务：
1. 夹爪应以力控方式合拢（不是瞬间到达位置）
2. 绳子应靠接触力被夹住（不是被传送）
3. 抬起和侧移时绳子应随夹爪移动（靠摩擦力）
4. 释放时绳子应自然落下
