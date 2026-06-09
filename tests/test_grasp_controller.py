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


def test_gripper_open_applies_symmetric_outward_force(grasp_controller):
    """Verify open_gripper applies symmetric outward forces."""
    grasp_controller.open_gripper()
    data = grasp_controller.data

    act1_id = grasp_controller._finger_act1_id
    act2_id = grasp_controller._finger_act2_id

    # Open: finger1 (-Y side) gets -FORCE, finger2 (+Y side) gets +FORCE
    assert data.ctrl[act1_id] < 0, (
        f"finger_actuator1 ctrl={data.ctrl[act1_id]}, expected negative (outward)"
    )
    assert data.ctrl[act2_id] > 0, (
        f"finger_actuator2 ctrl={data.ctrl[act2_id]}, expected positive (outward)"
    )


def test_gripper_close_applies_symmetric_inward_force(grasp_controller):
    """Verify close_gripper applies symmetric inward forces."""
    grasp_controller.close_gripper()
    data = grasp_controller.data

    act1_id = grasp_controller._finger_act1_id
    act2_id = grasp_controller._finger_act2_id

    # Close: finger1 (-Y side) gets +FORCE, finger2 (+Y side) gets -FORCE
    assert data.ctrl[act1_id] > 0, (
        f"finger_actuator1 ctrl={data.ctrl[act1_id]}, expected positive (inward)"
    )
    assert data.ctrl[act2_id] < 0, (
        f"finger_actuator2 ctrl={data.ctrl[act2_id]}, expected negative (inward)"
    )


def test_gripper_open_close_opposite_directions(grasp_controller):
    """Verify open and close apply opposite forces per finger."""
    grasp_controller.open_gripper()
    open_f1 = grasp_controller.data.ctrl[grasp_controller._finger_act1_id]
    open_f2 = grasp_controller.data.ctrl[grasp_controller._finger_act2_id]

    grasp_controller.close_gripper()
    close_f1 = grasp_controller.data.ctrl[grasp_controller._finger_act1_id]
    close_f2 = grasp_controller.data.ctrl[grasp_controller._finger_act2_id]

    # Open and close are opposite directions per finger
    assert open_f1 == pytest.approx(-close_f1, rel=1e-6)
    assert open_f2 == pytest.approx(-close_f2, rel=1e-6)
    # Same magnitude
    assert abs(open_f1) == pytest.approx(abs(open_f2), rel=1e-6)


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
