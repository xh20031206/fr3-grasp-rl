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
    FINGER_OPEN_POS = 0.04   # meters — fully open
    FINGER_CLOSE_POS = 0.0   # meters — fully closed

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
        """Open the gripper — fingers move apart symmetrically.

        finger_joint1 (axis=+Y): ctrl=0.04 → joint pos 0.04 → Y=+0.06
        finger_joint2 (axis=-Y): ctrl=-0.04 → joint pos -0.04 → Y=+0.02
        Distance: 0.04m (4cm apart)
        """
        self.data.ctrl[self._finger_act1_id] = self.FINGER_OPEN_POS    # 0.04
        self.data.ctrl[self._finger_act2_id] = -self.FINGER_OPEN_POS   # -0.04

    def close_gripper(self):
        """Close the gripper — fingers move to center symmetrically.

        finger_joint1 (axis=+Y): ctrl=0 → joint pos 0 → Y=+0.02
        finger_joint2 (axis=-Y): ctrl=0 → joint pos 0 → Y=-0.02
        Distance: 0.04m (fingers touching at center)
        """
        self.data.ctrl[self._finger_act1_id] = self.FINGER_CLOSE_POS   # 0.0
        self.data.ctrl[self._finger_act2_id] = self.FINGER_CLOSE_POS   # 0.0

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
