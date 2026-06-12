"""Tests for IK solver using Damped Least Squares method."""

import numpy as np
import mujoco
import pytest
import os
import sys

# Add parent directory to path so we can import ik_solver
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ik_solver import IKSolver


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
def ik_solver(model_and_data):
    """Create an IKSolver instance."""
    model, data = model_and_data
    return IKSolver(model, data)


def test_ik_solver_init(ik_solver):
    """Verify IKSolver can be created."""
    assert ik_solver is not None
    assert ik_solver.model is not None
    assert ik_solver.data is not None
    assert ik_solver.ee_site_name == "finger_left_site"


def test_ik_solver_init_custom_site(model_and_data):
    """Verify IKSolver can be created with a custom site name."""
    model, data = model_and_data
    solver = IKSolver(model, data, ee_site_name="finger_right_site")
    assert solver.ee_site_name == "finger_right_site"


def test_ik_solver_get_current_ee_pos(ik_solver):
    """Verify can get end-effector position as a 3D numpy array."""
    pos = ik_solver.get_current_ee_pos()
    assert isinstance(pos, np.ndarray)
    assert pos.shape == (3,)
    # The home position should have a non-zero, reasonable position
    # (arm is extended somewhere in workspace)
    assert np.isfinite(pos).all()


def test_ik_solver_solve(ik_solver):
    """Verify IK can solve to a reachable target position (within 1mm)."""
    # Choose a target position that is reachable for the FR3 arm
    # A position in front of the robot, at a moderate reach
    target_pos = np.array([0.5, 0.0, 0.3])

    converged = ik_solver.solve(target_pos)
    assert converged, "IK solver did not converge"

    # Check that the end-effector is within 1mm of the target
    final_pos = ik_solver.get_current_ee_pos()
    error = np.linalg.norm(final_pos - target_pos)
    assert error < 0.001, f"IK error {error:.6f}m exceeds 1mm tolerance"


def test_ik_solver_solve_already_at_target(ik_solver):
    """Verify solver returns True quickly when already at target."""
    current_pos = ik_solver.get_current_ee_pos()
    converged = ik_solver.solve(current_pos)
    assert converged, "IK solver should converge immediately when already at target"


def test_ik_solver_joint_limits(ik_solver):
    """Verify joint limits are respected after solving."""
    # Solve to a target that requires significant joint movement
    target_pos = np.array([0.4, 0.2, 0.4])
    ik_solver.solve(target_pos)

    # Check all 7 arm joints are within their limits
    data = ik_solver.data
    model = ik_solver.model
    for i in range(7):
        joint_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        q = data.qpos[qpos_addr]
        lo, hi = model.jnt_range[jnt_id]
        assert q >= lo - 1e-6, (
            f"{joint_name} value {q:.4f} below lower limit {lo:.4f}"
        )
        assert q <= hi + 1e-6, (
            f"{joint_name} value {q:.4f} above upper limit {hi:.4f}"
        )


def test_ik_solver_joint_limits_multiple_targets(ik_solver):
    """Verify joint limits for multiple different target positions."""
    targets = [
        np.array([0.5, 0.0, 0.3]),
        np.array([0.4, -0.2, 0.4]),
        np.array([0.3, 0.1, 0.5]),
    ]

    model = ik_solver.model
    data = ik_solver.data

    for target_pos in targets:
        # Reset to home before each solve
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        ik_solver.solve(target_pos)

        for i in range(7):
            joint_name = f"fr3v2_joint{i+1}"
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            qpos_addr = model.jnt_qposadr[jnt_id]
            q = data.qpos[qpos_addr]
            lo, hi = model.jnt_range[jnt_id]
            assert q >= lo - 1e-6, (
                f"Target {target_pos}: {joint_name} value {q:.4f} below lower limit {lo:.4f}"
            )
            assert q <= hi + 1e-6, (
                f"Target {target_pos}: {joint_name} value {q:.4f} above upper limit {hi:.4f}"
            )


def test_ik_solver_solve_with_interpolation(ik_solver):
    """Verify solve_with_interpolation returns a trajectory."""
    target_pos = np.array([0.5, 0.0, 0.3])
    trajectory = ik_solver.solve_with_interpolation(target_pos, n_steps=50)

    # Should return a list/array of joint configurations
    assert trajectory is not None
    assert len(trajectory) > 0
    # Each waypoint should be a 7-element array (7 arm joints)
    for waypoint in trajectory:
        assert len(waypoint) == 7


def test_ik_solver_solve_with_interpolation_reaches_target(ik_solver):
    """Verify the final waypoint of the trajectory reaches the target."""
    target_pos = np.array([0.5, 0.0, 0.3])
    trajectory = ik_solver.solve_with_interpolation(target_pos, n_steps=100)

    # Apply the final waypoint
    final_waypoint = trajectory[-1]
    for i in range(7):
        joint_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(
            ik_solver.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        qpos_addr = ik_solver.model.jnt_qposadr[jnt_id]
        ik_solver.data.qpos[qpos_addr] = final_waypoint[i]
    mujoco.mj_forward(ik_solver.model, ik_solver.data)

    final_pos = ik_solver.get_current_ee_pos()
    error = np.linalg.norm(final_pos - target_pos)
    assert error < 0.001, (
        f"Final trajectory waypoint error {error:.6f}m exceeds 1mm tolerance"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
