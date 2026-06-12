"""Main demo program for FR3 cube-grasp simulation.

Integrates IKSolver and GraspController into an interactive
MuJoCo viewer application.

Controls:
    space   - Start the grasp task
    q       - Quit
"""

import mujoco
import mujoco.viewer
import numpy as np
import sys
import os
import time
import threading

sys.path.insert(0, os.path.dirname(__file__))
from ik_solver import IKSolver
from grasp_controller import GraspController


CENTER_ALIGNMENT_TOLERANCE = 0.01


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_status(msg):
    """Print a status message with visual separator."""
    print(f"\n{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}")


def get_cube_center(model, data):
    """Return the world position of the cube body center."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    if body_id < 0:
        raise ValueError("Cube body not found in model")
    return data.xpos[body_id].copy()


def get_gripper_center(data, left_site_id, right_site_id):
    """Return the midpoint of the two gripper fingertip sites."""
    return (data.site_xpos[left_site_id] + data.site_xpos[right_site_id]) / 2.0


def print_cube_positions(model, data, stage_name):
    """Print key cube and gripper positions for debugging."""
    cube_pos = get_cube_center(model, data)
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_left_site')

    print(f"\n--- {stage_name} ---")
    print(f"  cube_center: [{cube_pos[0]:.6f}, {cube_pos[1]:.6f}, {cube_pos[2]:.6f}]")
    print(f"  EE z:        {data.site_xpos[ee_site_id][2]:.6f}")


def update_markers(viewer, model, data, left_site_id, right_site_id):
    """Update debug marker positions (green spheres) before viewer.sync()."""
    gripper_center = get_gripper_center(data, left_site_id, right_site_id)
    cube_center = get_cube_center(model, data)
    viewer.user_scn.geoms[0].pos[:] = gripper_center
    viewer.user_scn.geoms[1].pos[:] = cube_center


def get_arm_actuator_ids(model, joint_names):
    """Resolve arm actuator ids in the same order as joint_names."""
    act_ids = []
    for name in joint_names:
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if act_id < 0:
            raise ValueError(f"Actuator '{name}' not found")
        act_ids.append(act_id)
    return act_ids


def apply_trajectory(model, data, viewer, trajectory, ik_solver,
                     delay=0.02, markers=None, settle_steps=6,
                     grasp_ctrl=None):
    """Apply a joint trajectory through actuators, not qpos teleports.

    Parameters
    ----------
    model : mujoco.MjModel
    data : mujoco.MjData
    viewer : mujoco.viewer.Handle
    trajectory : list of np.ndarray
        Joint-angle waypoints (each length 7).
    ik_solver : IKSolver
        Used to look up joint names / qpos addresses.
    delay : float
        Seconds to wait between steps (default 0.02 = 20 ms).
    markers : dict or None
        If provided, must have keys 'left_site_id' and 'right_site_id'.
    """
    arm_act_ids = get_arm_actuator_ids(model, ik_solver.JOINT_NAMES)

    for step_i, q in enumerate(trajectory):
        for j, act_id in enumerate(arm_act_ids):
            data.ctrl[act_id] = q[j]

        for _ in range(settle_steps):
            mujoco.mj_step(model, data)

        if markers:
            update_markers(viewer, model, data,
                           markers['left_site_id'], markers['right_site_id'],
                           )
            # Print position every 50 waypoints.
            if step_i % 50 == 0:
                center = get_gripper_center(
                    data, markers['left_site_id'], markers['right_site_id']
                )
                cube = get_cube_center(model, data)
                dist = np.linalg.norm(center - cube)
                f1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
                f2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint2')
                f1_qpos = data.qpos[model.jnt_qposadr[f1_id]]
                f2_qpos = data.qpos[model.jnt_qposadr[f2_id]]
                f1_qvel = data.qvel[model.jnt_dofadr[f1_id]]
                f2_qvel = data.qvel[model.jnt_dofadr[f2_id]]
                extra = ""
                if grasp_ctrl is not None:
                    lc, rc = grasp_ctrl.get_finger_cube_contact_counts()
                    af1, af2 = grasp_ctrl.get_actuator_force()
                    extra = f" contacts=[L:{lc},R:{rc}] aforce=[{af1:+.2f},{af2:+.2f}]"
                print(f"    [step {step_i:3d}] EE=[{center[0]:.4f},{center[1]:.4f},{center[2]:.4f}] "
                      f"Cube=[{cube[0]:.4f},{cube[1]:.4f},{cube[2]:.4f}] dist={dist:.4f} "
                      f"qpos=[{f1_qpos:.5f},{f2_qpos:.5f}] qvel=[{f1_qvel:.4f},{f2_qvel:.4f}]{extra}")
        if viewer:
            viewer.sync()
        time.sleep(delay)


def wait_for_gripper_close(model, data, viewer, joint_angles,
                           target_pos=0.013, max_steps=1000, markers=None):
    """Wait until the gripper fingers reach *target_pos*, keeping arm joints fixed.

    Returns True if gripper closed within *max_steps*, False on timeout.
    """
    finger1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
    finger2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint2')
    qpos1_addr = model.jnt_qposadr[finger1_id]
    qpos2_addr = model.jnt_qposadr[finger2_id]

    # Resolve arm actuator ids so the arm is held by motors, not qpos locks.
    arm_act_ids = get_arm_actuator_ids(model, IKSolver.JOINT_NAMES)
    for name in IKSolver.JOINT_NAMES:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[act_id] = data.qpos[qpos_addr]

    for step in range(max_steps):
        # Hold arm joints steady through position actuators.
        for i, act_id in enumerate(arm_act_ids):
            data.ctrl[act_id] = joint_angles[i]

        mujoco.mj_step(model, data)
        if viewer:
            if markers:
                update_markers(viewer, model, data,
                               markers['left_site_id'], markers['right_site_id'],
                               )
            viewer.sync()

        pos1 = data.qpos[qpos1_addr]
        pos2 = data.qpos[qpos2_addr]
        finger_dist = abs(pos1 - pos2)

        # Print every 50 steps
        if step % 50 == 0:
            if markers:
                center = get_gripper_center(
                    data, markers['left_site_id'], markers['right_site_id']
                )
                cube = get_cube_center(model, data)
                ee_cube_dist = np.linalg.norm(center - cube)
                print(f"    [step {step:3d}] fingers=[{pos1:.5f},{pos2:.5f}] gap={finger_dist:.5f} "
                      f"EE=[{center[0]:.4f},{center[1]:.4f},{center[2]:.4f}] "
                      f"Cube=[{cube[0]:.4f},{cube[1]:.4f},{cube[2]:.4f}] dist={ee_cube_dist:.4f}")

        if finger_dist < target_pos:
            print(f"  Gripper closed at step {step}: finger_gap = {finger_dist:.5f}")
            return True

    print(f"  Gripper timeout: finger_gap = {finger_dist:.5f}")
    return False



# ---------------------------------------------------------------------------
# Main grasp workflow (follows task4_visualize.py pattern)
# ---------------------------------------------------------------------------

def run_grasp_task(model, data, viewer, markers=None):
    """Execute the full cube-grasp demo with slow visual movement."""

    print_status("Starting Cube Grasp Demo")

    # --- Initialise modules ---
    ik_solver = IKSolver(model, data)
    grasp_ctrl = GraspController(model, data)

    # --- Set cube position (dynamic body needs initial position) ---
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_qpos_addr = model.jnt_qposadr[cube_joint_id]
    data.qpos[cube_qpos_addr] = 0.6      # x
    data.qpos[cube_qpos_addr + 1] = 0.0  # y
    data.qpos[cube_qpos_addr + 2] = 0.02 # z (bottom on ground)
    data.qpos[cube_qpos_addr + 3] = 1.0  # quaternion w=1
    mujoco.mj_forward(model, data)

    # --- Compute targets from the current cube center ---
    grasp_pos = get_cube_center(model, data)
    pre_grasp_pos = grasp_pos.copy()
    pre_grasp_pos[2] += 0.10

    print(f"\n  Grasp target (cube center): {grasp_pos}")
    print(f"  Pre-grasp position:   {pre_grasp_pos}")
    print_cube_positions(model, data, "Initial state")

    # ================================================================
    # STEP 1: Open gripper (high kp for fast full-open)
    # ================================================================
    print_status("STEP 1 / 6: Open gripper (kp=30)")
    grasp_ctrl.open_gripper()
    for step_i in range(200):
        mujoco.mj_step(model, data)
        if markers:
            update_markers(viewer, model, data,
                           markers['left_site_id'], markers['right_site_id'],
                           )
        viewer.sync()
        if step_i % 50 == 0:
            gap = grasp_ctrl.get_finger_gap()
            f1, f2 = grasp_ctrl.get_actuator_force()
            lc, rc = grasp_ctrl.get_finger_cube_contact_counts()
            print(f"    [step {step_i:3d}] gap={gap:.5f}  force=[{f1:+.3f},{f2:+.3f}] "
                  f"cube_contacts=[L:{lc},R:{rc}]")
    # Verify fingers fully open
    gap = grasp_ctrl.get_finger_gap()
    print(f"  Gripper opened. gap={gap:.5f} (target >= 0.06)")
    print_cube_positions(model, data, "After gripper open")

    # ================================================================
    # STEP 2: Move to pre-grasp (10 cm above cube)
    # ================================================================
    print_status("STEP 2 / 6: Move to pre-grasp position")
    trajectory = ik_solver.solve_with_interpolation(pre_grasp_pos, n_steps=200)
    if trajectory:
        apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02, markers=markers)
        print("  Reached pre-grasp position.")
    else:
        print("  WARNING: IK failed for pre-grasp position.")
    print_cube_positions(model, data, "After move to pre-grasp")

    # ================================================================
    # STEP 3: Move gripper center onto cube center
    # ================================================================
    print_status("STEP 3 / 6: Align gripper center to cube center")
    descend_pos = get_cube_center(model, data)
    trajectory = ik_solver.solve_with_interpolation(descend_pos, n_steps=200)
    if trajectory:
        apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02, markers=markers)
        print("  Gripper center aligned to cube center.")
    else:
        print("  WARNING: IK failed for descent.")
    print_cube_positions(model, data, "After descend")

    left_site_for_alignment = markers['left_site_id'] if markers else mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, 'finger_left_site'
    )
    right_site_for_alignment = markers['right_site_id'] if markers else mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, 'finger_right_site'
    )

    current_cube_center = get_cube_center(model, data)
    current_gripper_center = get_gripper_center(
        data, left_site_for_alignment, right_site_for_alignment
    )
    center_error = np.linalg.norm(current_gripper_center - current_cube_center)
    if center_error > CENTER_ALIGNMENT_TOLERANCE:
        print(
            f"  Center error {center_error:.5f}m > "
            f"{CENTER_ALIGNMENT_TOLERANCE:.5f}m; realigning before close."
        )
        trajectory = ik_solver.solve_with_interpolation(
            current_cube_center, n_steps=80
        )
        if trajectory:
            apply_trajectory(
                model, data, viewer, trajectory, ik_solver,
                delay=0.02, markers=markers
            )
        current_cube_center = get_cube_center(model, data)
        current_gripper_center = get_gripper_center(
            data, left_site_for_alignment, right_site_for_alignment
        )
        center_error = np.linalg.norm(current_gripper_center - current_cube_center)

    print(f"  Center alignment error before close: {center_error:.5f}m")
    if center_error > CENTER_ALIGNMENT_TOLERANCE:
        print_status("STEP 4 / 6: SKIPPED (centers are not aligned)")
        print_status("STEP 5 / 6: SKIPPED")
        print_status("STEP 6 / 6: SKIPPED")
        return

    # ================================================================
    # STEP 4: Close gripper (position control + gap-based detection)
    #
    # Logic:
    #   1. Command fingers to close (position target = 0)
    #   2. If no object, fingers close fully and contact counts stay at 0
    #   3. If cube is pinched, both finger collision boxes contact cube geom
    #   4. Keep holding with position control (constant torque via forcerange)
    # ================================================================
    print_status(
        f"STEP 4 / 6: Close gripper (kp={grasp_ctrl.KP_CLOSE:g}, physical contacts)"
    )
    # Keep the last IK actuator targets active during closing.  Using the
    # measured qpos here would freeze any small servo lag before the gripper
    # has fully settled on the cube center.
    current_arm_targets = []
    arm_act_ids = get_arm_actuator_ids(model, ik_solver.JOINT_NAMES)
    for act_id in arm_act_ids:
        current_arm_targets.append(data.ctrl[act_id])

    grasp_ctrl.close_gripper()
    # Debug: verify kp and forcerange
    act1_id = grasp_ctrl._finger_act1_id
    print(f"  [DEBUG] kp={model.actuator_gainprm[act1_id, 0]:.1f}, "
          f"biasprm[1]={model.actuator_biasprm[act1_id, 1]:.1f}, "
          f"forcerange=[{model.actuator_forcerange[act1_id, 0]:.1f}, {model.actuator_forcerange[act1_id, 1]:.1f}]")
    for step_i in range(500):
        for i, act_id in enumerate(arm_act_ids):
            data.ctrl[act_id] = current_arm_targets[i]
        mujoco.mj_step(model, data)
        if markers:
            update_markers(viewer, model, data,
                           markers['left_site_id'], markers['right_site_id'],
                           )
        viewer.sync()
        if step_i % 100 == 0:
            gap = grasp_ctrl.get_finger_gap()
            f1, f2 = grasp_ctrl.get_actuator_force()
            lc, rc = grasp_ctrl.get_finger_cube_contact_counts()
            f1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
            f2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint2')
            f1_qpos = data.qpos[model.jnt_qposadr[f1_id]]
            f2_qpos = data.qpos[model.jnt_qposadr[f2_id]]
            f1_qvel = data.qvel[model.jnt_dofadr[f1_id]]
            f2_qvel = data.qvel[model.jnt_dofadr[f2_id]]
            # Expected force: kp*ctrl - 2*kp*qpos - kv*qvel (with ctrl=0)
            expected_f1 = -2 * grasp_ctrl.KP_CLOSE * f1_qpos - grasp_ctrl.KV_DEFAULT * f1_qvel
            print(f"    [step {step_i:3d}] gap={gap:.5f}  aforce=[{f1:+.3f},{f2:+.3f}] "
                  f"qpos=[{f1_qpos:+.5f},{f2_qpos:+.5f}] qvel=[{f1_qvel:+.4f},{f2_qvel:+.4f}] "
                  f"exp_f={expected_f1:+.3f} cube_contacts=[L:{lc},R:{rc}]")

    # Check grasp: if fingers didn't close fully, object is between them
    grasp_detected = grasp_ctrl.check_physical_cube_grasp()
    gap = grasp_ctrl.get_finger_gap()
    f1, f2 = grasp_ctrl.get_actuator_force()
    lc, rc = grasp_ctrl.get_finger_cube_contact_counts()
    if grasp_detected:
        print(f"  Physical grasp detected: cube_contacts=[L:{lc},R:{rc}], gap={gap:.5f}")
    else:
        print(f"  No physical cube grasp: cube_contacts=[L:{lc},R:{rc}], gap={gap:.5f}")
    # Hold: keep position target at center.
    grasp_ctrl.hold_gripper()
    print_cube_positions(model, data, "After gripper close")

    # ================================================================
    # STEP 5: Lift (only if gripper closed)
    # ================================================================
    if grasp_detected:
        print_status("STEP 5 / 6: Lift cube")

        lift_pos = get_gripper_center(
            data, left_site_for_alignment, right_site_for_alignment
        )
        lift_pos[2] += 0.15
        trajectory = ik_solver.solve_with_interpolation(lift_pos, n_steps=600)
        if trajectory:
            apply_trajectory(
                model, data, viewer, trajectory, ik_solver,
                delay=0.02, markers=markers, grasp_ctrl=grasp_ctrl
            )
            lift_contacts = grasp_ctrl.get_finger_cube_contact_counts()
            grasp_detected = grasp_ctrl.check_physical_cube_grasp()
            if grasp_detected:
                print(
                    f"  Lifted cube with contacts=[L:{lift_contacts[0]},R:{lift_contacts[1]}]."
                )
            else:
                print(
                    f"  Grasp lost during lift: contacts=[L:{lift_contacts[0]},R:{lift_contacts[1]}]."
                )
        else:
            print("  WARNING: IK failed for lift.")
            grasp_detected = False
        print_cube_positions(model, data, "After lift")

        # ============================================================
        # STEP 6: Move sideways (20 cm in +y) and release
        # ============================================================
        if not grasp_detected:
            print_status("STEP 6 / 6: SKIPPED (grasp lost during lift)")
        else:
            print_status("STEP 6 / 6: Move sideways and release")

            ee_pos = ik_solver.get_current_ee_pos()
            move_target = ee_pos.copy()
            move_target[1] += 0.20

            trajectory = ik_solver.solve_with_interpolation(move_target, n_steps=200)
            if trajectory:
                apply_trajectory(
                    model, data, viewer, trajectory, ik_solver,
                    delay=0.02, markers=markers, grasp_ctrl=grasp_ctrl
                )
                print("  Moved to release position.")
            else:
                print("  WARNING: IK failed for sideways move.")

            # Release: position control opens gently.
            grasp_ctrl.open_gripper()
            for step_i in range(100):
                mujoco.mj_step(model, data)
                if markers:
                    update_markers(viewer, model, data,
                                   markers['left_site_id'], markers['right_site_id'],
                                   )
                viewer.sync()
            print("  Released cube.")
            print_cube_positions(model, data, "After release")
    else:
        print_status("STEP 5 / 6: SKIPPED (grasp not detected)")
        print_status("STEP 6 / 6: SKIPPED")

    # --- Return to home ---
    print_status("Returning to home position")
    mujoco.mj_resetData(model, data)

    joint_angles_rad = [0, 0, 0, -1.57079, 0, 1.57079, 0]

    for i in range(7):
        jnt_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        data.qpos[qpos_addr] = joint_angles_rad[i]
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jnt_name)
        data.ctrl[act_id] = joint_angles_rad[i]

    # Reset cube position
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_qpos_addr = model.jnt_qposadr[cube_joint_id]
    data.qpos[cube_qpos_addr] = 0.6      # x
    data.qpos[cube_qpos_addr + 1] = 0.0  # y
    data.qpos[cube_qpos_addr + 2] = 0.02 # z
    data.qpos[cube_qpos_addr + 3] = 1.0  # quaternion w=1

    mujoco.mj_forward(model, data)
    print("  Home position restored.")

    print_status("DEMO COMPLETE")
    print("  Press 'space' to run again, or 'q' to quit.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    if not os.path.exists(xml_path):
        print(f"Error: Scene file not found: {xml_path}")
        sys.exit(1)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)

    # Set robot joint angles (home: joint4=-90deg, joint6=90deg)
    joint_angles_rad = [0, 0, 0, -1.57079, 0, 1.57079, 0]
    for i in range(7):
        jnt_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        data.qpos[qpos_addr] = joint_angles_rad[i]
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jnt_name)
        data.ctrl[act_id] = joint_angles_rad[i]

    # Set cube position (dynamic body needs initial position)
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_qpos_addr = model.jnt_qposadr[cube_joint_id]
    data.qpos[cube_qpos_addr] = 0.6      # x
    data.qpos[cube_qpos_addr + 1] = 0.0  # y
    data.qpos[cube_qpos_addr + 2] = 0.02 # z
    data.qpos[cube_qpos_addr + 3] = 1.0  # quaternion w=1

    mujoco.mj_forward(model, data)

    # Shared state for keyboard control
    state = {"run_task": False, "quit": False}
    lock = threading.Lock()

    def key_callback(key):
        """Handle keyboard input in the viewer."""
        if key == ord(' '):
            with lock:
                state["run_task"] = True
        elif key == ord('q') or key == ord('Q'):
            with lock:
                state["quit"] = True

    print("=" * 60)
    print("  FR3 Cube Grasp Demo")
    print("=" * 60)
    print("\n  Controls:")
    print("    space  - Start the grasp task")
    print("    q      - Quit")
    print("\n  Waiting for input...\n")

    with mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback
    ) as viewer:
        # Set camera
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.5, 0.5, 0.5]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = 0

        # --- Debug markers: two green spheres ---
        left_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_left_site')
        right_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_right_site')
        viewer.user_scn.ngeom = 2
        green = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)

        # Marker 0: gripper center (midpoint of two finger sites)
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[0],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.01, 0.0, 0.0]),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=green,
        )
        # Marker 1: cube center.
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[1],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.01, 0.0, 0.0]),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=green,
        )

        step_count = 0
        while viewer.is_running():
            with lock:
                should_run = state["run_task"]
                should_quit = state["quit"]
                if should_run:
                    state["run_task"] = False  # consume the flag

            if should_quit:
                print("\n  Quitting...")
                break

            if should_run:
                markers = {
                    'left_site_id': left_site_id,
                    'right_site_id': right_site_id,
                }
                run_grasp_task(model, data, viewer, markers=markers)

            # Keep the viewer alive: zero gripper ctrl to prevent drift.
            act1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'finger_actuator1')
            act2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'finger_actuator2')
            data.ctrl[act1_id] = 0.0
            data.ctrl[act2_id] = 0.0
            mujoco.mj_step(model, data)

            # Update marker positions
            gripper_center = get_gripper_center(data, left_site_id, right_site_id)
            cube_pos = get_cube_center(model, data)
            viewer.user_scn.geoms[0].pos[:] = gripper_center
            viewer.user_scn.geoms[1].pos[:] = cube_pos

            # Print positions every 100 steps
            step_count += 1
            if step_count % 100 == 0:
                dist = np.linalg.norm(gripper_center - cube_pos)
                print(f"  EE: [{gripper_center[0]:.4f}, {gripper_center[1]:.4f}, {gripper_center[2]:.4f}]  "
                      f"Cube: [{cube_pos[0]:.4f}, {cube_pos[1]:.4f}, {cube_pos[2]:.4f}]  "
                      f"dist={dist:.4f}")

            viewer.sync()

    print("Viewer closed.")


if __name__ == "__main__":
    main()
