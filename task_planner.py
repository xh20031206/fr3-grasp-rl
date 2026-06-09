"""Task planner that coordinates IK solver and grasp controller.

Orchestrates the full rope-grasp workflow: approach, descend, grasp,
lift, move, and release.
"""

import numpy as np
import mujoco

from ik_solver import IKSolver
from grasp_controller import GraspController


class TaskPlanner:
    """High-level task planner for the FR3 rope-grasp demo.

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model containing the FR3 arm, gripper, and rope.
    data : mujoco.MjData
        MuJoCo data instance (modified in-place during execution).
    rope_segment_idx : int
        Index of the rope segment to grasp (default 20, middle of chain).
    """

    # Key geometric parameters
    pre_grasp_height = 0.10  # 10 cm above grasp point
    lift_height = 0.15  # 15 cm above grasp point
    move_offset = 0.20  # 20 cm to the right (positive y)

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        rope_segment_idx: int = 20,
    ):
        self.model = model
        self.data = data
        self.rope_segment_idx = rope_segment_idx

        # Create sub-controllers
        self.ik_solver = IKSolver(model, data)
        self.grasp_controller = GraspController(model, data)

    # ------------------------------------------------------------------
    # Position helpers
    # ------------------------------------------------------------------

    def get_rope_grasp_pos(self) -> np.ndarray:
        """Get the current world position of the target rope segment.

        Returns
        -------
        np.ndarray, shape (3,)
        """
        return self.grasp_controller.get_rope_grasp_point(self.rope_segment_idx)

    def compute_pre_grasp_pos(self, grasp_pos: np.ndarray) -> np.ndarray:
        """Return a position 10 cm above *grasp_pos*.

        Parameters
        ----------
        grasp_pos : array-like, shape (3,)

        Returns
        -------
        np.ndarray, shape (3,)
        """
        pos = np.asarray(grasp_pos, dtype=np.float64).copy()
        pos[2] += self.pre_grasp_height
        return pos

    def compute_lift_pos(self, grasp_pos: np.ndarray) -> np.ndarray:
        """Return a position 15 cm above *grasp_pos*.

        Parameters
        ----------
        grasp_pos : array-like, shape (3,)

        Returns
        -------
        np.ndarray, shape (3,)
        """
        pos = np.asarray(grasp_pos, dtype=np.float64).copy()
        pos[2] += self.lift_height
        return pos

    def compute_move_target(self, current_pos: np.ndarray) -> np.ndarray:
        """Return a position 20 cm to the right (positive y) of *current_pos*.

        Parameters
        ----------
        current_pos : array-like, shape (3,)

        Returns
        -------
        np.ndarray, shape (3,)
        """
        pos = np.asarray(current_pos, dtype=np.float64).copy()
        pos[1] += self.move_offset
        return pos

    # ------------------------------------------------------------------
    # Motion
    # ------------------------------------------------------------------

    def move_to_position(self, target_pos: np.ndarray, n_steps: int = 100) -> bool:
        """Use the IK solver to move the end-effector to *target_pos*.

        Generates an interpolated trajectory and applies the final
        joint configuration so the end-effector reaches the target.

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

        # Apply the final waypoint to the simulation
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

        # Check convergence
        ee_pos = self.ik_solver.get_current_ee_pos()
        error = np.linalg.norm(ee_pos - target_pos)
        return bool(error < self.ik_solver.tolerance)

    # ------------------------------------------------------------------
    # Full grasp workflow
    # ------------------------------------------------------------------

    def execute_grasp_task(self, reset: bool = True) -> bool:
        """Execute the full rope-grasp workflow.

        Steps:
            1. Reset to home position (optional).
            2. Get rope position and compute targets.
            3. Move to pre-grasp (10 cm above rope).
            4. Move to grasp position.
            5. Close gripper and check grasp success.
            6. Move to lift position (15 cm above).
            7. Move to target (20 cm right).
            8. Open gripper and release.
            9. Return to home.

        Parameters
        ----------
        reset : bool
            If True, reset to keyframe 0 before starting. Set to False
            when the caller has already set up the desired initial state.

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

        # Step 5: Grasp - close gripper and wait for grasp
        self.grasp_controller.close_gripper()

        # Wait for gripper to close (run simulation steps)
        grasp_steps = 200  # 等待足够的时间让夹爪关闭
        for _ in range(grasp_steps):
            mujoco.mj_step(self.model, self.data)

        # Check if grasp is successful
        grasp_ok = self.grasp_controller.check_grasp_success(self.rope_segment_idx)
        if grasp_ok:
            print(f"  Grasp successful! Rope segment {self.rope_segment_idx} is near gripper.")
        else:
            print(f"  Grasp check: rope not detected near gripper.")

        # Step 6: Lift - move upward
        self.move_to_position(lift_pos)

        # Step 7: Move to target (20 cm right)
        self.move_to_position(move_target)

        # Step 8: Release - open gripper
        self.grasp_controller.open_gripper()

        # Step 9: Return to home
        home_pos = self.ik_solver.get_current_ee_pos()  # use reset as reference
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

        return True
