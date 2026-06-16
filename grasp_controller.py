"""Grasp controller for FR3 robot arm with position-controlled gripper.

Controls the Franka gripper (two finger joints) using position actuators
with force limiting.  Supports dynamic kp adjustment:
  - Opening: high kp -> fast, reliable full-open
  - Closing: low kp -> gentle, won't fling light objects

Grasp logic:
  1. Command fingers to close (position target = 0) with gentle kp
  2. If no object -> fingers close fully, force stays ~0
  3. If object -> fingers stop, force rises until hitting forcerange
  4. Force saturates -> grasp successful, constant torque hold
"""

import numpy as np
import mujoco


class GraspController:
    """Position-controlled gripper with force-limited holding.

    由于使用耦合约束，只需要控制 finger_actuator1
    finger_actuator2 会自动跟随（方向相反）

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model containing the FR3 arm, gripper, and cube.
    data : mujoco.MjData
        MuJoCo data instance (modified in-place during control).
    """

    # Gripper configuration
    FINGER_ACTUATOR_NAME = "finger_actuator1"
    FINGER_OPEN = 0.04   # meters — open position target
    FINGER_CLOSE = 0.0   # meters — closed position target (fingers at center)

    # kp presets
    KP_OPEN = 30.0   # high kp for fast opening
    KP_CLOSE = 800.0  # moderate: 500 too weak, 1500 too strong (pushes cube out)
    KV_DEFAULT = 2.0

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        # Resolve gripper actuator ID (只使用一个执行器)
        self._finger_act1_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.FINGER_ACTUATOR_NAME
        )
        if self._finger_act1_id < 0:
            raise ValueError(
                f"Actuator '{self.FINGER_ACTUATOR_NAME}' not found in model"
            )

    # ------------------------------------------------------------------
    # Dynamic kp adjustment
    # ------------------------------------------------------------------

    def set_kp(self, kp: float):
        """Set the position gain (kp) for the finger actuator.

        由于使用耦合约束，只需要设置 finger_actuator1 的 kp
        finger_actuator2 会自动跟随

        High kp → fast response (good for opening).
        Low kp → gentle motion (good for closing on light objects).

        MuJoCo position actuator:
          force = gainprm[0]*(ctrl - qpos) + bias
          bias  = biasprm[1]*qpos + biasprm[2]*qvel

        So force = kp*(ctrl - qpos) + (-kp)*qpos + (-kv)*qvel
                 = kp*ctrl - 2*kp*qpos - kv*qvel

        We update gainprm[0] and biasprm[1] (not biasprm[0]).
        """
        self.model.actuator_gainprm[self._finger_act1_id, 0] = kp
        self.model.actuator_biasprm[self._finger_act1_id, 1] = -kp

    # ------------------------------------------------------------------
    # Gripper control
    # ------------------------------------------------------------------

    def open_gripper(self):
        """Open the gripper to fully open position (high kp for speed).

        由于使用耦合约束，只需要控制 finger_actuator1
        finger_actuator2 会自动跟随（方向相反）
        """
        self.set_kp(self.KP_OPEN)
        self.data.ctrl[self._finger_act1_id] = self.FINGER_OPEN
        # finger_actuator2 通过耦合约束自动跟随

    def close_gripper(self):
        """Close the gripper gently (low kp).

        While no object is in the way, fingers close at moderate speed
        (position control).  Once fingers contact an object and the
        force hits the forcerange cap, the actuator automatically
        degrades to constant-torque mode — gentle, stable grip.

        由于使用耦合约束，只需要控制 finger_actuator1
        finger_actuator2 会自动跟随（方向相反）
        """
        self.set_kp(self.KP_CLOSE)
        self.data.ctrl[self._finger_act1_id] = self.FINGER_CLOSE
        # finger_actuator2 通过耦合约束自动跟随

    # kp for holding — much higher than closing to maintain grip during lift
    KP_HOLD = 8000.0
    # How far past center the fingers target during hold (meters).
    # This ensures force = KP_HOLD * (PAST_CENTER + qpos) > 0 even when qpos→0.
    PAST_CENTER = 0.003

    def hold_gripper(self):
        """Hold the gripper with strong, force-maintaining grip.

        Sets ctrl PAST the center position (into the object) so that even
        when the object deforms and qpos → 0, the actuator still applies
        significant inward force.  Uses KP_HOLD (much higher than KP_CLOSE)
        so the fingers act as stiff force holders.

        Force math for finger_joint1 (axis +y, inward = negative):
          ctrl = -PAST_CENTER, force = KP_HOLD * (-PAST_CENTER - qpos)
          qpos=0.004 → -56N,  qpos=0.002 → -40N,  qpos=0 → -24N

        Without PAST_CENTER (ctrl=0):
          qpos=0.004 → -32N,  qpos=0.002 → -16N,   qpos=0 → 0N  ← FAILS!

        由于使用耦合约束，只需要控制 finger_actuator1
        finger_actuator2 会自动跟随（方向相反）
        """
        self.set_kp(self.KP_HOLD)
        # finger_joint1: axis +y, inward force = negative
        self.data.ctrl[self._finger_act1_id] = -self.PAST_CENTER
        # finger_actuator2 通过耦合约束自动跟随

    # ------------------------------------------------------------------
    # Grasp state detection
    # ------------------------------------------------------------------

    def get_finger_gap(self) -> float:
        """Get the distance between the two finger tips in meters."""
        try:
            left_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_left_site"
            )
            right_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_right_site"
            )
            left_pos = self.data.site_xpos[left_id]
            right_pos = self.data.site_xpos[right_id]
            return float(np.linalg.norm(left_pos - right_pos))
        except Exception:
            return -1.0

    def get_actuator_force(self) -> tuple:
        """Get the current actuator forces (N·m) for finger actuators.

        由于使用耦合约束，只返回 finger_actuator1 的力
        finger_actuator2 的力是相等的（方向相反）
        """
        force1 = float(self.data.actuator_force[self._finger_act1_id])
        # 由于耦合约束，两个手指力相等，方向相反
        return (force1, -force1)

    def get_finger_cube_contact_counts(self) -> tuple:
        """Return real MuJoCo contact counts between each finger and the cube."""
        left_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_collision"
        )
        right_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_collision"
        )
        cube_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"
        )

        left_count = 0
        right_count = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1 = contact.geom1
            geom2 = contact.geom2
            other = None
            side = None

            if geom1 == left_geom:
                other = geom2
                side = "left"
            elif geom2 == left_geom:
                other = geom1
                side = "left"
            elif geom1 == right_geom:
                other = geom2
                side = "right"
            elif geom2 == right_geom:
                other = geom1
                side = "right"

            if other is None:
                continue

            if other == cube_geom:
                if side == "left":
                    left_count += 1
                else:
                    right_count += 1

        return left_count, right_count

    def check_physical_cube_grasp(self) -> bool:
        """Return True only when both fingers have real cube contacts."""
        left_count, right_count = self.get_finger_cube_contact_counts()
        return left_count > 0 and right_count > 0

    def check_grasp_success(self, gap_threshold: float = 0.015) -> bool:
        """Check if the gripper has grasped an object.

        Logic: if the fingers cannot close below gap_threshold after the
        closing phase, something is blocking them → object is grasped.

        Parameters
        ----------
        gap_threshold : float
            If finger gap > this value, assume an object is held (meters).
            Should be slightly larger than the object diameter.
        """
        gap = self.get_finger_gap()
        return gap > gap_threshold

    # ------------------------------------------------------------------
    # Cube interaction (helpers)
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
                self.model, mujoco.mjtObj.mjOBJ_SITE, "left_touch_center"
            )
            right_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "right_touch_center"
            )
            left_pos = self.data.site_xpos[left_id]
            right_pos = self.data.site_xpos[right_id]
            return (left_pos + right_pos) / 2.0
        except Exception:
            return self._get_body_pos("fr3_hand")

    def get_cube_grasp_point(self) -> np.ndarray:
        """Get the world position of the cube center."""
        return self._get_body_pos("cube")
