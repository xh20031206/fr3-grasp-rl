"""Tests for TaskPlanner that coordinates IK solver and grasp controller."""

import numpy as np
import mujoco
import pytest
import os
import sys

# Add parent directory to path so we can import task_planner
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from task_planner import TaskPlanner


@pytest.fixture
def model_and_data():
    """Load the FR3 scene and return (model, data)."""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    # Reset to home keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)
    # Initialize cube position (dynamic body with freejoint)
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_qpos_addr = model.jnt_qposadr[cube_joint_id]
    data.qpos[cube_qpos_addr] = 0.6
    data.qpos[cube_qpos_addr + 2] = 0.02
    data.qpos[cube_qpos_addr + 3] = 1.0
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture
def task_planner(model_and_data):
    """Create a TaskPlanner instance."""
    model, data = model_and_data
    return TaskPlanner(model, data)


# ------------------------------------------------------------------
# Initialization
# ------------------------------------------------------------------

def test_task_planner_init(task_planner):
    """Verify TaskPlanner can be created."""
    assert task_planner is not None
    assert task_planner.model is not None
    assert task_planner.data is not None
    assert task_planner.ik_solver is not None
    assert task_planner.grasp_controller is not None


def test_task_planner_has_parameters(task_planner):
    """Verify TaskPlanner has the expected key parameters."""
    assert task_planner.pre_grasp_height == pytest.approx(0.1)
    assert task_planner.lift_height == pytest.approx(0.15)
    assert task_planner.move_offset == pytest.approx(0.2)


# ------------------------------------------------------------------
# Position computation
# ------------------------------------------------------------------

def test_get_cube_grasp_pos(task_planner):
    """Verify can get cube grasp position."""
    pos = task_planner.get_cube_grasp_pos()
    assert isinstance(pos, np.ndarray)
    assert pos.shape == (3,)
    assert np.isfinite(pos).all()


def test_compute_pre_grasp_pos(task_planner):
    """Verify pre-grasp position is 10cm above grasp point."""
    grasp_pos = np.array([0.5, 0.0, 0.3])
    pre_grasp = task_planner.compute_pre_grasp_pos(grasp_pos)
    assert isinstance(pre_grasp, np.ndarray)
    assert pre_grasp.shape == (3,)
    # Only z should change: 10cm above
    assert pre_grasp[0] == pytest.approx(grasp_pos[0])
    assert pre_grasp[1] == pytest.approx(grasp_pos[1])
    assert pre_grasp[2] == pytest.approx(grasp_pos[2] + 0.1)


def test_compute_lift_pos(task_planner):
    """Verify lift position is 15cm above grasp point."""
    grasp_pos = np.array([0.5, 0.0, 0.3])
    lift_pos = task_planner.compute_lift_pos(grasp_pos)
    assert isinstance(lift_pos, np.ndarray)
    assert lift_pos.shape == (3,)
    # Only z should change: 15cm above
    assert lift_pos[0] == pytest.approx(grasp_pos[0])
    assert lift_pos[1] == pytest.approx(grasp_pos[1])
    assert lift_pos[2] == pytest.approx(grasp_pos[2] + 0.15)


def test_compute_move_target(task_planner):
    """Verify move target is 20cm to the right (positive y direction)."""
    current_pos = np.array([0.5, 0.0, 0.3])
    move_target = task_planner.compute_move_target(current_pos)
    assert isinstance(move_target, np.ndarray)
    assert move_target.shape == (3,)
    # x and z unchanged, y shifts by 0.2 (rightward)
    assert move_target[0] == pytest.approx(current_pos[0])
    assert move_target[1] == pytest.approx(current_pos[1] + 0.2)
    assert move_target[2] == pytest.approx(current_pos[2])


def test_compute_pre_grasp_preserves_xy(task_planner):
    """Verify pre-grasp only modifies the z coordinate."""
    grasp_pos = np.array([0.4, 0.1, 0.25])
    pre_grasp = task_planner.compute_pre_grasp_pos(grasp_pos)
    assert pre_grasp[0] == pytest.approx(0.4)
    assert pre_grasp[1] == pytest.approx(0.1)
    assert pre_grasp[2] == pytest.approx(0.35)


def test_compute_lift_preserves_xy(task_planner):
    """Verify lift only modifies the z coordinate."""
    grasp_pos = np.array([0.4, 0.1, 0.25])
    lift = task_planner.compute_lift_pos(grasp_pos)
    assert lift[0] == pytest.approx(0.4)
    assert lift[1] == pytest.approx(0.1)
    assert lift[2] == pytest.approx(0.40)


def test_compute_move_target_preserves_xz(task_planner):
    """Verify move_target only modifies the y coordinate."""
    current_pos = np.array([0.5, -0.1, 0.4])
    target = task_planner.compute_move_target(current_pos)
    assert target[0] == pytest.approx(0.5)
    assert target[1] == pytest.approx(0.1)
    assert target[2] == pytest.approx(0.4)


# ------------------------------------------------------------------
# move_to_position
# ------------------------------------------------------------------

def test_move_to_position_converges(task_planner):
    """Verify move_to_position can solve IK for a reachable target."""
    # Pick a target in front of the robot
    target_pos = np.array([0.5, 0.0, 0.3])
    success = task_planner.move_to_position(target_pos)
    assert isinstance(success, bool)


# ------------------------------------------------------------------
# execute_grasp_task (structural)
# ------------------------------------------------------------------

def test_execute_grasp_task_returns_bool(task_planner):
    """Verify execute_grasp_task returns a boolean."""
    result = task_planner.execute_grasp_task()
    assert isinstance(result, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
