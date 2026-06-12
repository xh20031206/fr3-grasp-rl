"""FR3 MuJoCo simulation - load model and launch interactive viewer."""

import mujoco
import mujoco.viewer
import numpy as np
import sys
import os
if sys.platform == "win32":
    import msvcrt
else:
    print("Error: This script requires Windows (msvcrt).")
    sys.exit(1)

# Finger joint ranges: left 0~0.04 m, right -0.04~0 m.
FINGER_LEFT_OPEN = 0.04
FINGER_RIGHT_OPEN = -0.04
FINGER_CLOSE = 0.0


def main():
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    if not os.path.exists(xml_path):
        print(f"Error: Model file not found: {xml_path}")
        sys.exit(1)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # Get site IDs for finger distance measurement
    left_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "finger_left_site")
    right_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "finger_right_site")

    print(f"Model loaded: {model.nq} DoF, {model.nu} actuators")
    print(f"Finger sites: left={left_site_id}, right={right_site_id}")
    print(f"Actuator 7: {model.actuator(7).name}")
    print(f"Actuator 8: {model.actuator(8).name}")
    print("\nControls:")
    print("  'g' : toggle gripper open/close")
    print("  'q' : quit")
    print("\n(Click this terminal window before pressing keys!)")
    print()

    gripper_open = False
    step_count = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.4]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30

        while viewer.is_running():
            # Non-blocking keyboard read
            if msvcrt.kbhit():
                raw = msvcrt.getch()
                key = raw.decode("utf-8", errors="ignore").lower()
                if key == "q":
                    break
                elif key == "g":
                    gripper_open = not gripper_open
                    left_target = FINGER_LEFT_OPEN if gripper_open else FINGER_CLOSE
                    right_target = FINGER_RIGHT_OPEN if gripper_open else FINGER_CLOSE
                    data.ctrl[7] = left_target
                    data.ctrl[8] = right_target
                    state = "OPEN" if gripper_open else "CLOSED"
                    print(
                        f"Gripper -> {state} "
                        f"(left={left_target:.4f}, right={right_target:.4f})"
                    )

            mujoco.mj_step(model, data)
            viewer.sync()

            # Print finger distance every 100 steps
            step_count += 1
            if step_count % 100 == 0:
                left_pos = data.site_xpos[left_site_id].copy()
                right_pos = data.site_xpos[right_site_id].copy()
                dist = np.linalg.norm(left_pos - right_pos)
                j1 = data.qpos[model.jnt('finger_joint1').qposadr[0]]
                j2 = data.qpos[model.jnt('finger_joint2').qposadr[0]]
                print(f"[step {step_count:6d}] dist={dist:.5f}m  "
                      f"j1={j1:.5f} j2={j2:.5f}  "
                      f"L_y={left_pos[1]:.5f} R_y={right_pos[1]:.5f}")

    print("Exiting.")


if __name__ == "__main__":
    main()
