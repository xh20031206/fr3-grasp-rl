"""Load FR3 scene and launch interactive viewer (no control)."""

import mujoco
import mujoco.viewer
import sys
import os

if sys.platform == "win32":
    import msvcrt


def main():
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Set robot home position
    joint_angles = [0, 0, 0, -1.57079, 0, 1.57079, 0]
    for i in range(7):
        jnt_name = f"fr3v2_joint{i+1}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
        data.qpos[model.jnt_qposadr[jnt_id]] = joint_angles[i]
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jnt_name)
        data.ctrl[act_id] = joint_angles[i]

    # Set cube position
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    addr = model.jnt_qposadr[cube_jid]
    data.qpos[addr] = 0.6
    data.qpos[addr + 2] = 0.02
    data.qpos[addr + 3] = 1.0

    mujoco.mj_forward(model, data)
    print(f"Model: {model.nq} DoF, {model.nu} actuators, {model.nbody} bodies")
    print("Controls: 'g' toggle gripper, 'q' quit")

    gripper_open = False
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.4, 0, 0.3]
        viewer.cam.distance = 1.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25

        while viewer.is_running():
            if msvcrt.kbhit():
                key = msvcrt.getch().decode("utf-8", errors="ignore").lower()
                if key == "q":
                    break
                elif key == "g":
                    gripper_open = not gripper_open
                    a1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator1")
                    a2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator2")
                    data.ctrl[a1] = 0.04 if gripper_open else 0.0
                    data.ctrl[a2] = -0.04 if gripper_open else 0.0
                    print(f"Gripper {'OPEN' if gripper_open else 'CLOSED'}")

            mujoco.mj_step(model, data)
            viewer.sync()

    print("Done.")


if __name__ == "__main__":
    main()
