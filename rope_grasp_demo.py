"""Main demo program for FR3 rope-grasp simulation.

Integrates IKSolver, GraspController, and TaskPlanner into an interactive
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
from task_planner import TaskPlanner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_status(msg):
    """Print a status message with visual separator."""
    print(f"\n{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}")


def print_rope_positions(model, data, stage_name):
    """Print key rope and gripper positions for debugging."""
    rope_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'rope_base')
    rope_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'rope_base')
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_left_site')

    print(f"\n--- {stage_name} ---")
    print(f"  rope_base z: {data.xpos[rope_base_id][2]:.6f}")
    print(f"  rope_base z:     {data.xpos[rope_base_id][2]:.6f}")
    print(f"  EE z:        {data.site_xpos[ee_site_id][2]:.6f}")


def update_markers(viewer, data, left_site_id, right_site_id, rope_base_id):
    """Update debug marker positions (green spheres) before viewer.sync()."""
    left_pos = data.site_xpos[left_site_id]
    right_pos = data.site_xpos[right_site_id]
    gripper_center = (left_pos + right_pos) / 2.0
    viewer.user_scn.geoms[0].pos[:] = gripper_center
    viewer.user_scn.geoms[1].pos[:] = data.xpos[rope_base_id]


def apply_trajectory(model, data, viewer, trajectory, ik_solver,
                     delay=0.02, markers=None):
    """Apply a joint trajectory step-by-step with viewer sync and delay.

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
        If provided, must have keys 'left_site_id', 'right_site_id', 'rope_base_id'.
    """
    for step_i, q in enumerate(trajectory):
        for j, jnt_name in enumerate(ik_solver.JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
            qpos_addr = model.jnt_qposadr[jnt_id]
            data.qpos[qpos_addr] = q[j]
        mujoco.mj_forward(model, data)
        if markers:
            update_markers(viewer, data,
                           markers['left_site_id'], markers['right_site_id'],
                           markers['rope_base_id'])
            # Print position every 50 steps
            if step_i % 50 == 0:
                left = data.site_xpos[markers['left_site_id']]
                right = data.site_xpos[markers['right_site_id']]
                center = (left + right) / 2.0
                rope = data.xpos[markers['rope_base_id']]
                dist = np.linalg.norm(center - rope)
                f1 = data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')]]
                f2 = data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint2')]]
                print(f"    [step {step_i:3d}] EE=[{center[0]:.4f},{center[1]:.4f},{center[2]:.4f}] "
                      f"Rope=[{rope[0]:.4f},{rope[1]:.4f},{rope[2]:.4f}] dist={dist:.4f} "
                      f"fingers=[{f1:.4f},{f2:.4f}]")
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

    # Resolve arm joint qpos addresses
    joint_addrs = []
    for name in IKSolver.JOINT_NAMES:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        joint_addrs.append(model.jnt_qposadr[jnt_id])

    for step in range(max_steps):
        # Hold arm joints steady
        for i, addr in enumerate(joint_addrs):
            data.qpos[addr] = joint_angles[i]

        mujoco.mj_step(model, data)
        if viewer:
            if markers:
                update_markers(viewer, data,
                               markers['left_site_id'], markers['right_site_id'],
                               markers['rope_base_id'])
            viewer.sync()

        pos1 = data.qpos[qpos1_addr]
        pos2 = data.qpos[qpos2_addr]
        finger_dist = abs(pos1 - pos2)

        # Print every 50 steps
        if step % 50 == 0:
            if markers:
                left = data.site_xpos[markers['left_site_id']]
                right = data.site_xpos[markers['right_site_id']]
                center = (left + right) / 2.0
                rope = data.xpos[markers['rope_base_id']]
                ee_rope_dist = np.linalg.norm(center - rope)
                print(f"    [step {step:3d}] fingers=[{pos1:.5f},{pos2:.5f}] gap={finger_dist:.5f} "
                      f"EE=[{center[0]:.4f},{center[1]:.4f},{center[2]:.4f}] "
                      f"Rope=[{rope[0]:.4f},{rope[1]:.4f},{rope[2]:.4f}] dist={ee_rope_dist:.4f}")

        if finger_dist < target_pos:
            print(f"  Gripper closed at step {step}: finger_gap = {finger_dist:.5f}")
            return True

    print(f"  Gripper timeout: finger_gap = {finger_dist:.5f}")
    return False



# ---------------------------------------------------------------------------
# Main grasp workflow (follows task4_visualize.py pattern)
# ---------------------------------------------------------------------------

def run_grasp_task(model, data, viewer, markers=None):
    """Execute the full rope-grasp demo with slow visual movement."""

    print_status("Starting Rope Grasp Demo")

    # --- Initialise modules ---
    ik_solver = IKSolver(model, data)
    grasp_ctrl = GraspController(model, data)
    planner = TaskPlanner(model, data)

    # --- Set rope position manually ---
    rope_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'rope_free')
    rope_qpos_addr = model.jnt_qposadr[rope_joint_id]
    data.qpos[rope_qpos_addr] = 0.5
    data.qpos[rope_qpos_addr + 1] = 0.0
    data.qpos[rope_qpos_addr + 2] = 0.108
    data.qpos[rope_qpos_addr + 3] = 1.0  # quaternion w=1
    mujoco.mj_forward(model, data)

    # --- Compute targets ---
    grasp_pos = grasp_ctrl.get_rope_grasp_point(20)
    pre_grasp_pos = grasp_pos.copy()
    pre_grasp_pos[2] += 0.10

    print(f"\n  Grasp target (rope_base): {grasp_pos}")
    print(f"  Pre-grasp position:   {pre_grasp_pos}")
    print_rope_positions(model, data, "Initial state")

    # ================================================================
    # STEP 1: Open gripper
    # ================================================================
    print_status("STEP 1 / 6: Open gripper")
    grasp_ctrl.open_gripper()
    for _ in range(50):
        mujoco.mj_step(model, data)
        if markers:
            update_markers(viewer, data,
                           markers['left_site_id'], markers['right_site_id'],
                           markers['rope_base_id'])
        viewer.sync()
    print("  Gripper opened.")
    print_rope_positions(model, data, "After gripper open")

    # ================================================================
    # STEP 2: Move to pre-grasp (10 cm above rope)
    # ================================================================
    print_status("STEP 2 / 6: Move to pre-grasp position")
    trajectory = ik_solver.solve_with_interpolation(pre_grasp_pos, n_steps=200)
    if trajectory:
        apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02, markers=markers)
        print("  Reached pre-grasp position.")
    else:
        print("  WARNING: IK failed for pre-grasp position.")
    print_rope_positions(model, data, "After move to pre-grasp")

    # ================================================================
    # STEP 3: Descend to rope (2 cm above grasp point)
    # ================================================================
    print_status("STEP 3 / 6: Descend to rope")
    descend_pos = grasp_pos.copy()
    descend_pos[2] -= 0.015  # 15mm below rope so fingers envelop it
    trajectory = ik_solver.solve_with_interpolation(descend_pos, n_steps=200)
    if trajectory:
        apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02, markers=markers)
        print("  Descended to rope.")
    else:
        print("  WARNING: IK failed for descent.")
    print_rope_positions(model, data, "After descend")

    # ================================================================
    # STEP 4: Close gripper and wait for full close
    # ================================================================
    print_status("STEP 4 / 6: Close gripper (waiting for full close)")
    # Save current arm joint angles so we can hold them steady
    current_joint_angles = []
    joint_addrs = []
    for jnt_name in ik_solver.JOINT_NAMES:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        current_joint_angles.append(data.qpos[qpos_addr])
        joint_addrs.append(qpos_addr)

    grasp_ctrl.close_gripper()
    for step_i in range(300):
        for i, addr in enumerate(joint_addrs):
            data.qpos[addr] = current_joint_angles[i]
        mujoco.mj_step(model, data)
        if markers:
            update_markers(viewer, data,
                           markers['left_site_id'], markers['right_site_id'],
                           markers['rope_base_id'])
        viewer.sync()
        if step_i % 50 == 0:
            f1 = data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')]]
            f2 = data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint2')]]
            print(f"    [step {step_i:3d}] fingers=[{f1:.5f},{f2:.5f}] gap={abs(f1-f2):.5f}")
    grasp_ctrl.hold_gripper()
    gripper_closed = True
    print("  Gripper closed.")
    print_rope_positions(model, data, "After gripper close")

    # ================================================================
    # STEP 5: Lift (only if gripper closed)
    # ================================================================
    if gripper_closed:
        print_status("STEP 5 / 6: Lift rope")

        lift_pos = grasp_pos.copy()
        lift_pos[2] += 0.15
        trajectory = ik_solver.solve_with_interpolation(lift_pos, n_steps=200)
        if trajectory:
            apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02, markers=markers)
            print("  Lifted rope.")
        else:
            print("  WARNING: IK failed for lift.")
        print_rope_positions(model, data, "After lift")

        # ============================================================
        # STEP 6: Move sideways (20 cm in +y) and release
        # ============================================================
        print_status("STEP 6 / 6: Move sideways and release")

        ee_pos = ik_solver.get_current_ee_pos()
        move_target = ee_pos.copy()
        move_target[1] += 0.20

        trajectory = ik_solver.solve_with_interpolation(move_target, n_steps=200)
        if trajectory:
            apply_trajectory(model, data, viewer, trajectory, ik_solver, delay=0.02, markers=markers)
            print("  Moved to release position.")
        else:
            print("  WARNING: IK failed for sideways move.")

        # Release
        grasp_ctrl.open_gripper()
        for _ in range(50):
            mujoco.mj_step(model, data)
            if markers:
                update_markers(viewer, data,
                               markers['left_site_id'], markers['right_site_id'],
                               markers['rope_base_id'])
            viewer.sync()
        print("  Released rope.")
        print_rope_positions(model, data, "After release")
    else:
        print_status("STEP 5 / 6: SKIPPED (gripper did not close)")
        print_status("STEP 6 / 6: SKIPPED")

    # --- Return to home ---
    print_status("Returning to home position")
    mujoco.mj_resetData(model, data)

    # 重新设置机器人关节角度
    joint_angles_rad = [0, 0, 0, -1.57079, 0, 1.57079, 0]
    for i in range(7):
        jnt_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        data.qpos[qpos_addr] = joint_angles_rad[i]
        # 同步设置 ctrl，避免 mj_step 时执行器将关节拉回 0
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jnt_name)
        data.ctrl[act_id] = joint_angles_rad[i]

    # 重新设置绳索位置
    rope_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'rope_free')
    rope_qpos_addr = model.jnt_qposadr[rope_joint_id]
    data.qpos[rope_qpos_addr] = 0.5
    data.qpos[rope_qpos_addr + 1] = 0.0
    data.qpos[rope_qpos_addr + 2] = 0.108
    data.qpos[rope_qpos_addr + 3] = 1.0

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

    # 手动设置初始状态（不使用 keyframe）
    mujoco.mj_resetData(model, data)

    # 设置机器人关节角度 (home: joint4=-90°, joint6=90°)
    joint_angles_rad = [0, 0, 0, -1.57079, 0, 1.57079, 0]
    for i in range(7):
        jnt_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
        qpos_addr = model.jnt_qposadr[jnt_id]
        data.qpos[qpos_addr] = joint_angles_rad[i]
        # 同步设置 ctrl，避免 mj_step 时执行器将关节拉回 0
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jnt_name)
        data.ctrl[act_id] = joint_angles_rad[i]

    # 设置绳索位置
    rope_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'rope_free')
    rope_qpos_addr = model.jnt_qposadr[rope_joint_id]
    data.qpos[rope_qpos_addr] = 0.5
    data.qpos[rope_qpos_addr + 1] = 0.0
    data.qpos[rope_qpos_addr + 2] = 0.108
    data.qpos[rope_qpos_addr + 3] = 1.0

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
    print("  FR3 Rope Grasp Demo")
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
        ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_left_site')
        left_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_left_site')
        right_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'finger_right_site')
        rope_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'rope_base')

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
        # Marker 1: target rope segment (rope_base)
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
                    'rope_base_id': rope_base_id,
                }
                run_grasp_task(model, data, viewer, markers=markers)

            # Keep the viewer alive — zero gripper ctrl to prevent drift
            act1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'finger_actuator1')
            act2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'finger_actuator2')
            data.ctrl[act1_id] = 0.0
            data.ctrl[act2_id] = 0.0
            mujoco.mj_step(model, data)

            # Update marker positions and print
            left_pos = data.site_xpos[left_site_id]
            right_pos = data.site_xpos[right_site_id]
            gripper_center = (left_pos + right_pos) / 2.0
            rope_pos = data.xpos[rope_base_id].copy()
            viewer.user_scn.geoms[0].pos[:] = gripper_center
            viewer.user_scn.geoms[1].pos[:] = rope_pos

            # Print positions every 100 steps
            step_count += 1
            if step_count % 100 == 0:
                dist = np.linalg.norm(gripper_center - rope_pos)
                print(f"  EE: [{gripper_center[0]:.4f}, {gripper_center[1]:.4f}, {gripper_center[2]:.4f}]  "
                      f"Rope: [{rope_pos[0]:.4f}, {rope_pos[1]:.4f}, {rope_pos[2]:.4f}]  "
                      f"dist={dist:.4f}")

            viewer.sync()

    print("Viewer closed.")


if __name__ == "__main__":
    main()
