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
    FORCE_MAG = 20.0   # Newtons — closing/opening force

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
        """Open the gripper by applying symmetric outward forces.

        finger_joint1 (axis=+Y): +FORCE → +Y (outward)
        finger_joint2 (axis=-Y): -FORCE → +Y along -axis = -Y (outward)
        """
        self.data.ctrl[self._finger_act1_id] = self.FORCE_MAG    # +1N
        self.data.ctrl[self._finger_act2_id] = -self.FORCE_MAG   # -1N

    def close_gripper(self):
        """Close the gripper by applying symmetric inward forces.

        finger_joint1 (axis=+Y): -FORCE → -Y (inward toward center)
        finger_joint2 (axis=-Y): +FORCE → -Y along -axis = +Y (inward toward center)
        """
        self.data.ctrl[self._finger_act1_id] = -self.FORCE_MAG   # -20N
        self.data.ctrl[self._finger_act2_id] = self.FORCE_MAG    # +20N

    def hold_gripper(self):
        """Hold the gripper with reduced force to maintain grip."""
        hold = self.FORCE_MAG * 0.25  # 25% of closing force
        self.data.ctrl[self._finger_act1_id] = -hold
        self.data.ctrl[self._finger_act2_id] = hold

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
