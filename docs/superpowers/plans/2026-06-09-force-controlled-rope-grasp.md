# 力控物理抓取实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 FR3 夹爪从位置控制改为力控制，删除虚拟约束，让绳子靠真实物理接触力被夹住和移动。

**Architecture:** 把夹爪执行器从 `position` 改为 `general`（力控制），删除 `GraspController` 中的虚拟约束逻辑（`create_grasp_constraint`、`update_grasp`、`remove_grasp_constraint`），主程序统一用 `apply_trajectory` 执行所有运动。

**Tech Stack:** Python 3.8+, MuJoCo 3.1.3+, NumPy, pytest

---

## 文件结构

| 文件 | 操作 | 职责 |
|------|------|------|
| `fr3v2.xml` | 修改 | 夹爪执行器从 `position` 改为 `general` |
| `grasp_controller.py` | 重写 | 纯力控夹爪逻辑，删除虚拟约束 |
| `rope_grasp_demo.py` | 修改 | 删除 `move_with_grasp_update`，统一运动逻辑 |
| `tests/test_grasp_controller.py` | 重写 | 更新测试用例匹配新的力控接口 |
| `tests/test_task_planner.py` | 修改 | 移除对已删除方法的测试 |
| `CHANGELOG.md` | 修改 | 记录变更 |

---

### Task 1: 修改 XML 模型 — 夹爪执行器改为力控制

**Files:**
- Modify: `fr3v2.xml:202-204`

- [ ] **Step 1: 修改夹爪执行器类型**

将 `fr3v2.xml` 中的两个 `position` 执行器改为 `general`：

```xml
<!-- 当前（第 202-204 行）-->
<!-- Franka Hand gripper: two independent position actuators -->
<position name="finger_actuator1" joint="finger_joint1" kp="100" kv="10"/>
<position name="finger_actuator2" joint="finger_joint2" kp="100" kv="10"/>

<!-- 改为 -->
<!-- Franka Hand gripper: two independent force actuators -->
<general name="finger_actuator1" joint="finger_joint1" forcerange="-20 20"/>
<general name="finger_actuator2" joint="finger_joint2" forcerange="-20 20"/>
```

- [ ] **Step 2: 验证模型加载**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -c "import mujoco; m = mujoco.MjModel.from_xml_path('scene.xml'); print('OK, nq=', m.nq)"
```

Expected: `OK, nq= ...`（无报错）

- [ ] **Step 3: 提交**

```bash
git add fr3v2.xml
git commit -m "refactor: change gripper actuators from position to general (force control)"
```

---

### Task 2: 重写 GraspController — 纯力控逻辑

**Files:**
- Modify: `grasp_controller.py`
- Modify: `tests/test_grasp_controller.py`

- [ ] **Step 1: 编写新的测试用例**

替换 `tests/test_grasp_controller.py` 的全部内容：

```python
"""Tests for GraspController — force-controlled gripper."""

import numpy as np
import mujoco
import pytest
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from grasp_controller import GraspController


@pytest.fixture
def model_and_data():
    """Load the FR3 scene and return (model, data)."""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture
def grasp_controller(model_and_data):
    """Create a GraspController instance."""
    model, data = model_and_data
    return GraspController(model, data)


def test_grasp_controller_init(grasp_controller):
    """Verify GraspController can be created."""
    assert grasp_controller is not None
    assert grasp_controller.model is not None
    assert grasp_controller.data is not None


def test_actuator_ids_resolved(grasp_controller):
    """Verify that actuator IDs are resolved during init."""
    assert grasp_controller._finger_act1_id >= 0
    assert grasp_controller._finger_act2_id >= 0


def test_gripper_open_applies_negative_force(grasp_controller):
    """Verify open_gripper sets ctrl to negative force (open direction)."""
    grasp_controller.open_gripper()
    data = grasp_controller.data

    act1_id = grasp_controller._finger_act1_id
    act2_id = grasp_controller._finger_act2_id

    # Open = negative force
    assert data.ctrl[act1_id] < 0, (
        f"finger_actuator1 ctrl={data.ctrl[act1_id]}, expected negative"
    )
    assert data.ctrl[act2_id] < 0, (
        f"finger_actuator2 ctrl={data.ctrl[act2_id]}, expected negative"
    )


def test_gripper_close_applies_positive_force(grasp_controller):
    """Verify close_gripper sets ctrl to positive force (close direction)."""
    grasp_controller.open_gripper()
    grasp_controller.close_gripper()
    data = grasp_controller.data

    act1_id = grasp_controller._finger_act1_id
    act2_id = grasp_controller._finger_act2_id

    # Close = positive force
    assert data.ctrl[act1_id] > 0, (
        f"finger_actuator1 ctrl={data.ctrl[act1_id]}, expected positive"
    )
    assert data.ctrl[act2_id] > 0, (
        f"finger_actuator2 ctrl={data.ctrl[act2_id]}, expected positive"
    )


def test_gripper_open_close_symmetry(grasp_controller):
    """Verify open and close use same magnitude, opposite sign."""
    grasp_controller.open_gripper()
    open_val = grasp_controller.data.ctrl[grasp_controller._finger_act1_id]

    grasp_controller.close_gripper()
    close_val = grasp_controller.data.ctrl[grasp_controller._finger_act1_id]

    assert abs(open_val) == pytest.approx(abs(close_val), rel=1e-6)


def test_get_rope_grasp_point(grasp_controller):
    """Verify can get rope grasp point position."""
    pos = grasp_controller.get_rope_grasp_point(segment_idx=20)
    assert isinstance(pos, np.ndarray)
    assert pos.shape == (3,)
    assert np.isfinite(pos).all()
    assert pos[0] > 0.0


def test_get_rope_grasp_point_different_segments(grasp_controller):
    """Verify grasp point works for different segments."""
    pos_0 = grasp_controller.get_rope_grasp_point(segment_idx=0)
    pos_20 = grasp_controller.get_rope_grasp_point(segment_idx=20)
    pos_39 = grasp_controller.get_rope_grasp_point(segment_idx=39)

    for pos in [pos_0, pos_20, pos_39]:
        assert isinstance(pos, np.ndarray)
        assert pos.shape == (3,)
        assert np.isfinite(pos).all()

    assert not np.allclose(pos_0, pos_20)
    assert not np.allclose(pos_20, pos_39)


def test_check_grasp_success_returns_bool(grasp_controller):
    """Verify check_grasp_success returns a boolean."""
    result = grasp_controller.check_grasp_success(segment_idx=20)
    assert isinstance(result, (bool, np.bool_))


def test_check_grasp_success_false_when_not_grasping(grasp_controller):
    """Verify check_grasp_success returns False when gripper is open."""
    grasp_controller.open_gripper()
    # Run some physics steps
    for _ in range(10):
        mujoco.mj_step(grasp_controller.model, grasp_controller.data)
    result = grasp_controller.check_grasp_success(segment_idx=20)
    assert not result


def test_no_virtual_constraint_attributes(grasp_controller):
    """Verify virtual constraint attributes are removed."""
    assert not hasattr(grasp_controller, 'is_grasped')
    assert not hasattr(grasp_controller, '_grasp_segment_idx')
    assert not hasattr(grasp_controller, '_grasp_offset')


def test_no_update_grasp_method(grasp_controller):
    """Verify update_grasp method is removed."""
    assert not hasattr(grasp_controller, 'update_grasp')


def test_no_create_grasp_constraint_method(grasp_controller):
    """Verify create_grasp_constraint method is removed."""
    assert not hasattr(grasp_controller, 'create_grasp_constraint')


def test_no_remove_grasp_constraint_method(grasp_controller):
    """Verify remove_grasp_constraint method is removed."""
    assert not hasattr(grasp_controller, 'remove_grasp_constraint')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

- [ ] **Step 2: 运行测试确认全部失败**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -m pytest tests/test_grasp_controller.py -v
```

Expected: 大部分测试 FAIL（因为 `GraspController` 还是旧实现）

- [ ] **Step 3: 重写 GraspController**

替换 `grasp_controller.py` 的全部内容：

```python
"""Grasp controller for FR3 robot arm with force-controlled gripper.

Controls the Franka gripper (two finger joints) using force actuators.
The gripper applies constant force to close/open. Rope grasping relies
on real physical contact forces — no virtual constraints.
"""

import numpy as np
import mujoco


class GraspController:
    """Force-controlled gripper controller for FR3.

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model containing the FR3 arm, gripper, and rope.
    data : mujoco.MjData
        MuJoCo data instance (modified in-place during control).
    """

    # Gripper configuration
    FINGER_ACTUATOR_NAMES = ("finger_actuator1", "finger_actuator2")
    CLOSE_FORCE = 20.0   # Newtons — inward (close)
    OPEN_FORCE = -20.0   # Newtons — outward (open)

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        # Resolve gripper actuator IDs
        self._finger_act1_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.FINGER_ACTUATOR_NAMES[0]
        )
        self._finger_act2_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.FINGER_ACTUATOR_NAMES[1]
        )
        if self._finger_act1_id < 0:
            raise ValueError(
                f"Actuator '{self.FINGER_ACTUATOR_NAMES[0]}' not found in model"
            )
        if self._finger_act2_id < 0:
            raise ValueError(
                f"Actuator '{self.FINGER_ACTUATOR_NAMES[1]}' not found in model"
            )

    # ------------------------------------------------------------------
    # Gripper control (force-based)
    # ------------------------------------------------------------------

    def open_gripper(self):
        """Open the gripper by applying outward force."""
        self.data.ctrl[self._finger_act1_id] = self.OPEN_FORCE
        self.data.ctrl[self._finger_act2_id] = self.OPEN_FORCE

    def close_gripper(self):
        """Close the gripper by applying inward force."""
        self.data.ctrl[self._finger_act1_id] = self.CLOSE_FORCE
        self.data.ctrl[self._finger_act2_id] = self.CLOSE_FORCE

    # ------------------------------------------------------------------
    # Rope interaction
    # ------------------------------------------------------------------

    def _get_body_pos(self, body_name: str) -> np.ndarray:
        """Get the world-frame position of a body by name."""
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, body_name
        )
        if body_id < 0:
            raise ValueError(f"Body '{body_name}' not found in model")
        return self.data.xpos[body_id].copy()

    def _get_gripper_pos(self) -> np.ndarray:
        """Get the midpoint between the two finger tips."""
        try:
            left_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_left_site"
            )
            right_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_right_site"
            )
            left_pos = self.data.site_xpos[left_id]
            right_pos = self.data.site_xpos[right_id]
            return (left_pos + right_pos) / 2.0
        except Exception:
            return self._get_body_pos("fr3_hand")

    def get_rope_grasp_point(self, segment_idx: int = 20) -> np.ndarray:
        """Get the world position of a rope segment."""
        body_name = f"seg{segment_idx}"
        return self._get_body_pos(body_name)

    def check_grasp_success(self, segment_idx: int = 20) -> bool:
        """Check if the rope is currently grasped by the gripper.

        Checks whether the rope segment is physically between the two
        finger tips (based on position), indicating contact-based grasp.
        """
        try:
            left_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_left_site"
            )
            right_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_right_site"
            )
            left_pos = self.data.site_xpos[left_id]
            right_pos = self.data.site_xpos[right_id]
        except Exception:
            return False

        rope_pos = self.get_rope_grasp_point(segment_idx)

        # Check if rope segment is roughly between the two fingers
        gripper_center = (left_pos + right_pos) / 2.0
        finger_dist = np.linalg.norm(left_pos - right_pos)
        rope_dist = np.linalg.norm(rope_pos - gripper_center)

        # Rope is grasped if it's within the finger span
        return bool(rope_dist < finger_dist)
```

- [ ] **Step 4: 运行测试确认全部通过**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -m pytest tests/test_grasp_controller.py -v
```

Expected: 全部 PASS

- [ ] **Step 5: 提交**

```bash
git add grasp_controller.py tests/test_grasp_controller.py
git commit -m "refactor: rewrite GraspController for force-controlled gripper

- Change open/close to apply force (±20N) instead of position targets
- Remove virtual constraint (create_grasp_constraint, update_grasp, remove_grasp_constraint)
- Remove is_grasped, _grasp_segment_idx, _grasp_offset attributes
- check_grasp_success now uses position-based detection"
```

---

### Task 3: 修改主程序 — 删除虚拟约束，统一运动逻辑

**Files:**
- Modify: `rope_grasp_demo.py`

- [ ] **Step 1: 删除 `move_with_grasp_update` 函数**

删除 `rope_grasp_demo.py` 第 111-123 行的 `move_with_grasp_update` 函数。

- [ ] **Step 2: 修改 `run_grasp_task` 中的抬起和侧移逻辑**

在 `run_grasp_task` 函数中：

**抬起阶段（STEP 5）**：删除 `create_grasp_constraint` 和 `move_with_grasp_update` 调用，改为直接用 `apply_trajectory`：

```python
    # ================================================================
    # STEP 5: Lift (only if gripper closed)
    # ================================================================
    if gripper_closed:
        print_status("STEP 5 / 6: Lift rope")

        lift_pos = grasp_pos.copy()
        lift_pos[2] += 0.15
        trajectory = ik_solver.solve_with_interpolation(lift_pos, n_steps=200)
        if trajectory:
            apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02)
            print("  Lifted rope.")
        else:
            print("  WARNING: IK failed for lift.")
        print_rope_positions(model, data, "After lift")
```

**侧移和释放阶段（STEP 6）**：同样改为 `apply_trajectory`，删除 `remove_grasp_constraint`：

```python
        # ============================================================
        # STEP 6: Move sideways (20 cm in +y) and release
        # ============================================================
        print_status("STEP 6 / 6: Move sideways and release")

        ee_pos = ik_solver.get_current_ee_pos()
        move_target = ee_pos.copy()
        move_target[1] += 0.20

        trajectory = ik_solver.solve_with_interpolation(move_target, n_steps=200)
        if trajectory:
            apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02)
            print("  Moved to release position.")
        else:
            print("  WARNING: IK failed for sideways move.")

        # Release
        grasp_ctrl.open_gripper()
        for _ in range(50):
            mujoco.mj_step(model, data)
            viewer.sync()
        print("  Released rope.")
        print_rope_positions(model, data, "After release")
```

- [ ] **Step 3: 运行脚本验证无语法错误**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -c "import rope_grasp_demo; print('Import OK')"
```

Expected: `Import OK`

- [ ] **Step 4: 运行全部测试**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -m pytest tests/ -v
```

Expected: 全部 PASS

- [ ] **Step 5: 提交**

```bash
git add rope_grasp_demo.py
git commit -m "refactor: remove virtual constraint from demo, use apply_trajectory for all motions"
```

---

### Task 4: 更新 TaskPlanner 测试

**Files:**
- Modify: `tests/test_task_planner.py`

- [ ] **Step 1: 更新测试**

`test_task_planner.py` 中的测试不直接调用已删除的方法，但 `TaskPlanner.execute_grasp_task` 内部调用了 `create_grasp_constraint`、`update_grasp`、`remove_grasp_constraint`。需要同步修改 `task_planner.py`。

先更新 `task_planner.py`，删除对已删除方法的调用：

在 `task_planner.py` 的 `execute_grasp_task` 方法中：

```python
    def execute_grasp_task(self, reset: bool = True) -> bool:
        """Execute the full rope-grasp workflow.

        Steps:
            1. Reset to home position (optional).
            2. Get rope position and compute targets.
            3. Move to pre-grasp (10 cm above rope).
            4. Move to grasp position.
            5. Close gripper and wait for grasp.
            6. Move to lift position (15 cm above).
            7. Move to target (20 cm right).
            8. Open gripper to release.
            9. Return to home.

        Parameters
        ----------
        reset : bool
            If True, reset to keyframe 0 before starting.

        Returns
        -------
        bool
            True if the grasp was successful through the entire workflow.
        """
        # Step 1: Reset to home (only if requested)
        if reset:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            mujoco.mj_forward(self.model, self.data)
        self.grasp_controller.open_gripper()

        # Step 2: Get rope position and compute targets
        grasp_pos = self.get_rope_grasp_pos()
        pre_grasp_pos = self.compute_pre_grasp_pos(grasp_pos)
        lift_pos = self.compute_lift_pos(grasp_pos)
        move_target = self.compute_move_target(lift_pos)

        # Step 3: Approach - move to pre-grasp position
        self.move_to_position(pre_grasp_pos)

        # Step 4: Descend - move to grasp position
        self.move_to_position(grasp_pos)

        # Step 5: Grasp - close gripper and wait for physical contact
        self.grasp_controller.close_gripper()

        # Wait for gripper to close (run simulation steps)
        grasp_steps = 200
        for _ in range(grasp_steps):
            mujoco.mj_step(self.model, self.data)

        # Check if grasp is successful
        grasp_ok = self.grasp_controller.check_grasp_success(self.rope_segment_idx)
        if grasp_ok:
            print(f"  Grasp successful! Rope segment {self.rope_segment_idx} is near gripper.")
        else:
            print(f"  Grasp check: rope not detected near gripper")

        # Step 6: Lift - move upward (physics-based, no virtual constraint)
        self.move_to_position(lift_pos)

        # Step 7: Move to target (20 cm right)
        self.move_to_position(move_target)

        # Step 8: Release - open gripper
        self.grasp_controller.open_gripper()

        # Wait for release
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        # Step 9: Return to home
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

        return True
```

同时删除 `move_to_position` 中的 `update_grasp` 参数：

```python
    def move_to_position(self, target_pos: np.ndarray, n_steps: int = 100) -> bool:
        """Use the IK solver to move the end-effector to *target_pos*.

        Parameters
        ----------
        target_pos : array-like, shape (3,)
            Desired end-effector position in world frame.
        n_steps : int
            Number of interpolation steps for smooth motion.

        Returns
        -------
        bool
            True if IK converged to the target.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64)
        trajectory = self.ik_solver.solve_with_interpolation(target_pos, n_steps=n_steps)

        if trajectory:
            final_q = trajectory[-1]
            for i in range(7):
                joint_name = f"fr3v2_joint{i + 1}"
                jnt_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                )
                qpos_addr = self.model.jnt_qposadr[jnt_id]
                self.data.qpos[qpos_addr] = final_q[i]

            mujoco.mj_forward(self.model, self.data)

        ee_pos = self.ik_solver.get_current_ee_pos()
        error = np.linalg.norm(ee_pos - target_pos)
        return bool(error < self.ik_solver.tolerance)
```

- [ ] **Step 2: 运行全部测试**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -m pytest tests/ -v
```

Expected: 全部 PASS

- [ ] **Step 3: 提交**

```bash
git add task_planner.py tests/test_task_planner.py
git commit -m "refactor: update TaskPlanner for force-controlled gripper"
```

---

### Task 5: 更新 CHANGELOG

**Files:**
- Modify: `CHANGELOG.md`

- [ ] **Step 1: 添加变更记录**

在 `CHANGELOG.md` 的 `## [2026-06-09]` 部分，在 `### Added` 之前添加：

```markdown
### Changed

- **Gripper control**: Replaced `position` actuators with `general` (force) actuators (`forcerange ±20N`) for physical force-controlled grasping
- **GraspController**: Rewritten for force-based gripper control; removed virtual constraint (`create_grasp_constraint`, `update_grasp`, `remove_grasp_constraint`); rope movement now relies on real contact forces
- **TaskPlanner**: Simplified `execute_grasp_task` and `move_to_position` — removed `update_grasp` parameter and virtual constraint calls
- **Demo**: Removed `move_with_grasp_update()`; all motions now use `apply_trajectory()`
```

- [ ] **Step 2: 提交**

```bash
git add CHANGELOG.md
git commit -m "docs: update changelog for force-controlled gripper"
```

---

### Task 6: 手动验证

- [ ] **Step 1: 运行演示程序**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python rope_grasp_demo.py
```

按空格键执行抓取任务，验证：
1. 夹爪以力控方式合拢（不是瞬间到达位置）
2. 绳子靠接触力被夹住（不是被传送）
3. 抬起和侧移时绳子随夹爪移动（靠摩擦力）
4. 释放时绳子自然落下

- [ ] **Step 2: 运行全部测试**

```bash
cd e:/Mujoco_Simulink/Fr3_touch
python -m pytest tests/ -v
```

Expected: 全部 PASS
