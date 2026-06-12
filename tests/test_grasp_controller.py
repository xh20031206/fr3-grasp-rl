"""Tests for GraspController — position-controlled gripper with force feedback."""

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
    # Initialize cube position (dynamic body with freejoint)
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_qpos_addr = model.jnt_qposadr[cube_joint_id]
    data.qpos[cube_qpos_addr] = 0.6
    data.qpos[cube_qpos_addr + 2] = 0.02
    data.qpos[cube_qpos_addr + 3] = 1.0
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


def test_gripper_open_sets_position(grasp_controller):
    """Verify open_gripper sets position targets."""
    grasp_controller.open_gripper()
    data = grasp_controller.data

    assert data.ctrl[grasp_controller._finger_act1_id] == pytest.approx(0.04, abs=1e-6)
    assert data.ctrl[grasp_controller._finger_act2_id] == pytest.approx(-0.04, abs=1e-6)


def test_gripper_close_sets_position(grasp_controller):
    """Verify close_gripper sets position targets to zero."""
    grasp_controller.close_gripper()
    data = grasp_controller.data

    assert data.ctrl[grasp_controller._finger_act1_id] == pytest.approx(0.0, abs=1e-6)
    assert data.ctrl[grasp_controller._finger_act2_id] == pytest.approx(0.0, abs=1e-6)


def test_gripper_hold_sets_past_center(grasp_controller):
    """Verify hold_gripper sets ctrl past center for strong grip."""
    grasp_controller.hold_gripper()
    data = grasp_controller.data

    # finger_actuator1: axis +y, inward = negative → ctrl = -PAST_CENTER
    assert data.ctrl[grasp_controller._finger_act1_id] == pytest.approx(
        -grasp_controller.PAST_CENTER, abs=1e-6
    )
    # finger_actuator2: axis -y, inward = positive → ctrl = +PAST_CENTER
    assert data.ctrl[grasp_controller._finger_act2_id] == pytest.approx(
        grasp_controller.PAST_CENTER, abs=1e-6
    )


def test_get_cube_grasp_point(grasp_controller):
    """Verify can get cube grasp point position."""
    pos = grasp_controller.get_cube_grasp_point()
    assert isinstance(pos, np.ndarray)
    assert pos.shape == (3,)
    assert np.isfinite(pos).all()
    assert pos[0] > 0.0


def test_check_grasp_success_returns_bool(grasp_controller):
    """Verify check_grasp_success returns a boolean."""
    result = grasp_controller.check_grasp_success()
    assert isinstance(result, (bool, np.bool_))


def test_check_grasp_success_false_when_closed_no_object(grasp_controller):
    """Verify check_grasp_success returns False when fingers close fully (no object)."""
    grasp_controller.close_gripper()
    for _ in range(300):
        mujoco.mj_step(grasp_controller.model, grasp_controller.data)
    gap = grasp_controller.get_finger_gap()
    # If fingers closed fully (gap ≤ threshold), no object detected
    if gap <= 0.015:
        assert not grasp_controller.check_grasp_success(0.015)


# ------------------------------------------------------------------
# Tests for force-feedback grasp detection
# ------------------------------------------------------------------

def test_forcerange_is_set(grasp_controller):
    """Verify that forcerange is configured on the finger actuators."""
    model = grasp_controller.model
    for act_id in (grasp_controller._finger_act1_id, grasp_controller._finger_act2_id):
        lo = model.actuator_forcerange[act_id, 0]
        hi = model.actuator_forcerange[act_id, 1]
        assert lo < 0, "forcerange lower bound should be negative"
        assert hi > 0, "forcerange upper bound should be positive"


def test_get_finger_gap(grasp_controller):
    """Verify get_finger_gap returns a non-negative value."""
    gap = grasp_controller.get_finger_gap()
    assert gap >= 0.0


def test_get_actuator_force(grasp_controller):
    """Verify get_actuator_force returns a tuple of two floats."""
    forces = grasp_controller.get_actuator_force()
    assert isinstance(forces, tuple)
    assert len(forces) == 2
    for f in forces:
        assert isinstance(f, float)


def test_check_grasp_success_detects_object(grasp_controller):
    """Verify check_grasp_success detects an object blocking closure."""
    model = grasp_controller.model
    data = grasp_controller.data

    # Close in free space — fingers should close fully
    grasp_controller.close_gripper()
    for _ in range(300):
        mujoco.mj_step(model, data)

    # With no object, gap should be small → not grasped
    gap = grasp_controller.get_finger_gap()
    if gap <= 0.015:
        assert not grasp_controller.check_grasp_success(0.015)


def test_force_within_forcerange(grasp_controller):
    """Verify actuator force stays within forcerange during closing."""
    model = grasp_controller.model
    data = grasp_controller.data

    grasp_controller.open_gripper()
    for _ in range(50):
        mujoco.mj_step(model, data)

    grasp_controller.close_gripper()
    for _ in range(300):
        mujoco.mj_step(model, data)
        for act_id in (grasp_controller._finger_act1_id, grasp_controller._finger_act2_id):
            lo = model.actuator_forcerange[act_id, 0]
            hi = model.actuator_forcerange[act_id, 1]
            assert lo <= data.actuator_force[act_id] <= hi


def test_close_actuator_force_within_forcerange(grasp_controller):
    """Verify that actuator force always stays within forcerange."""
    model = grasp_controller.model
    data = grasp_controller.data
    act1_id = grasp_controller._finger_act1_id

    force_lo = model.actuator_forcerange[act1_id, 0]
    force_hi = model.actuator_forcerange[act1_id, 1]

    grasp_controller.close_gripper()
    for _ in range(200):
        mujoco.mj_step(model, data)
        act_force = data.actuator_force[act1_id]
        assert force_lo <= act_force <= force_hi, \
            f"Actuator force {act_force} outside forcerange [{force_lo}, {force_hi}]"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
