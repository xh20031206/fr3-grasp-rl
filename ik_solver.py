"""Inverse Kinematics solver for FR3 robot arm using Damped Least Squares method.

Uses MuJoCo's Jacobian computation to solve IK for the 7-DOF FR3 arm,
controlling the end-effector (finger_left_site by default).
"""

import numpy as np
import mujoco


class IKSolver:
    """Inverse Kinematics solver using Jacobian-based Damped Least Squares (DLS).

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model.
    data : mujoco.MjData
        MuJoCo data (modified in-place during solving).
    ee_site_name : str
        Name of the end-effector site in the model.
    max_iter : int
        Maximum number of IK iterations.
    tolerance : float
        Position error tolerance in meters (default 0.001 = 1mm).
    damping : float
        Damping factor lambda for DLS: delta_q = J^T (J J^T + lambda^2 I)^{-1} e.
    """

    # Joint names for the 7-DOF FR3 arm
    JOINT_NAMES = [f"fr3v2_joint{i}" for i in range(1, 8)]

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ee_site_name: str = "left_touch_center",
        max_iter: int = 100,
        tolerance: float = 0.001,
        damping: float = 0.1,
    ):
        self.model = model
        self.data = data
        self.ee_site_name = ee_site_name
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.damping = damping

        # Resolve site ID
        self._site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.ee_site_name
        )
        if self._site_id < 0:
            raise ValueError(f"Site '{self.ee_site_name}' not found in model")

        # Resolve both finger sites for gripper center computation
        self._left_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_center"
        )
        self._right_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_center"
        )

        # Resolve joint IDs and qpos addresses for the 7 arm joints
        self._joint_ids = []
        self._qpos_addrs = []
        for name in self.JOINT_NAMES:
            jnt_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            if jnt_id < 0:
                raise ValueError(f"Joint '{name}' not found in model")
            self._joint_ids.append(jnt_id)
            self._qpos_addrs.append(self.model.jnt_qposadr[jnt_id])

        self._joint_ids = np.array(self._joint_ids, dtype=np.int32)
        self._qpos_addrs = np.array(self._qpos_addrs, dtype=np.int32)

        # Cache joint limits
        self._joint_lower = self.model.jnt_range[self._joint_ids, 0].copy()
        self._joint_upper = self.model.jnt_range[self._joint_ids, 1].copy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_current_ee_pos(self) -> np.ndarray:
        """Return the current gripper center position (3D) in world frame.

        The gripper center is the midpoint of finger_left_site and
        finger_right_site.

        Returns
        -------
        np.ndarray, shape (3,)
        """
        mujoco.mj_forward(self.model, self.data)
        left = self.data.site_xpos[self._left_site_id]
        right = self.data.site_xpos[self._right_site_id]
        return (left + right) / 2.0

    def solve(self, target_pos: np.ndarray) -> bool:
        """Solve IK to move the end-effector to *target_pos*.

        Uses Damped Least Squares iteration on the positional Jacobian of
        the 7 arm joints.  Joint limits are clamped after each step.

        Parameters
        ----------
        target_pos : array-like, shape (3,)
            Desired end-effector position in world frame.

        Returns
        -------
        bool
            True if converged within tolerance, False if max_iter reached.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64)
        n_joints = len(self._joint_ids)

        # Allocate Jacobian buffers (MuJoCo wants pre-allocated arrays)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        lam_sq = self.damping ** 2
        I3 = np.eye(3)

        for _ in range(self.max_iter):
            # Forward kinematics to get current gripper center
            mujoco.mj_forward(self.model, self.data)
            left_pos = self.data.site_xpos[self._left_site_id].copy()
            right_pos = self.data.site_xpos[self._right_site_id].copy()
            current_pos = (left_pos + right_pos) / 2.0

            # Position error
            error = target_pos - current_pos
            if np.linalg.norm(error) < self.tolerance:
                return True

            # Compute Jacobian of gripper center (average of two finger sites)
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._left_site_id)
            J_left = jacp.copy()
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._right_site_id)
            J_right = jacp.copy()

            # Extract columns for the 7 arm joints
            dof_addrs = self.model.jnt_dofadr[self._joint_ids]
            J = (J_left[:, dof_addrs] + J_right[:, dof_addrs]) / 2.0  # shape (3, 7)

            # Damped Least Squares:  delta_q = J^T (J J^T + lambda^2 I)^{-1} error
            JJT = J @ J.T + lam_sq * I3
            delta_q = J.T @ np.linalg.solve(JJT, error)

            # Update joint positions
            current_q = np.array(
                [self.data.qpos[a] for a in self._qpos_addrs], dtype=np.float64
            )
            new_q = current_q + delta_q

            # Clamp to joint limits
            new_q = np.clip(new_q, self._joint_lower, self._joint_upper)

            # Write back
            for i, addr in enumerate(self._qpos_addrs):
                self.data.qpos[addr] = new_q[i]

        # Final check
        mujoco.mj_forward(self.model, self.data)
        left_pos = self.data.site_xpos[self._left_site_id].copy()
        right_pos = self.data.site_xpos[self._right_site_id].copy()
        current_pos = (left_pos + right_pos) / 2.0
        return bool(np.linalg.norm(target_pos - current_pos) < self.tolerance)

    def solve_with_interpolation(
        self, target_pos: np.ndarray, n_steps: int = 100
    ) -> list:
        """Generate a joint-space trajectory from the current configuration
        to one that places the end-effector at *target_pos*.

        First solves IK for the target, then linearly interpolates joint
        angles from the starting configuration to the solved one.

        Parameters
        ----------
        target_pos : array-like, shape (3,)
            Desired end-effector position in world frame.
        n_steps : int
            Number of interpolation waypoints (including start and end).

        Returns
        -------
        list of np.ndarray
            Each element is a length-7 array of joint angles.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64)

        # Record the full dynamic state.  IK itself is a kinematic solve and
        # temporarily writes qpos, but trajectory execution should be left to
        # the physics/controller layer.
        start_qpos = self.data.qpos.copy()
        start_qvel = self.data.qvel.copy()
        start_ctrl = self.data.ctrl.copy()
        start_q = np.array(
            [start_qpos[a] for a in self._qpos_addrs], dtype=np.float64
        )

        # Solve IK (modifies self.data.qpos in-place)
        converged = self.solve(target_pos)
        if not converged:
            import warnings
            warnings.warn(
                f"IK did not converge for target {target_pos}. "
                "Trajectory uses best-effort solution."
            )

        # Record solved joint configuration
        end_q = np.array(
            [self.data.qpos[a] for a in self._qpos_addrs], dtype=np.float64
        )

        # Restore the simulation state so callers can execute the returned
        # trajectory through actuators and contacts instead of teleporting.
        self.data.qpos[:] = start_qpos
        self.data.qvel[:] = start_qvel
        self.data.ctrl[:] = start_ctrl
        mujoco.mj_forward(self.model, self.data)

        # Linear interpolation in joint space
        trajectory = []
        for step in range(n_steps):
            alpha = step / max(n_steps - 1, 1)
            q = (1.0 - alpha) * start_q + alpha * end_q
            q = np.clip(q, self._joint_lower, self._joint_upper)
            trajectory.append(q)

        # Make sure the last waypoint is exactly the solved config
        if n_steps > 0:
            trajectory[-1] = end_q.copy()

        return trajectory
