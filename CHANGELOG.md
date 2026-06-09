# Changelog – Franka Robotics FR3 Rope Grasp

All notable changes to this project will be documented in this file.

## [2026-06-09]

### Changed

- **Gripper control**: Replaced `position` actuators with `general` (force) actuators (`forcerange ±20N`) for physical force-controlled grasping
- **GraspController**: Rewritten for force-based gripper control; removed virtual constraint (`create_grasp_constraint`, `update_grasp`, `remove_grasp_constraint`); rope movement now relies on real contact forces
- **TaskPlanner**: Simplified `execute_grasp_task` and `move_to_position` — removed `update_grasp` parameter and virtual constraint calls
- **Demo**: Removed `move_with_grasp_update()`; all motions now use `apply_trajectory()`

### Added

- **IK Solver** (`ik_solver.py`): Jacobian-based Damped Least Squares IK for 7-DOF arm, with joint limit clamping and trajectory interpolation
- **Grasp Controller** (`grasp_controller.py`): Gripper open/close control, rope grasp point calculation, grasp constraint management
- **Task Planner** (`task_planner.py`): Full grasp workflow orchestration (approach → descend → grasp → lift → move → release)
- **Main Demo** (`rope_grasp_demo.py`): Interactive MuJoCo viewer with space-key trigger for rope grasp task
- **Scene**: Added cube (0.1m) and 40-segment rope to simulation scene
- **Tests**: Unit tests for IK solver, grasp controller, task planner, and scene loading
- `requirements.txt` for dependency management

### Fixed

- **Actuator ctrl sync**: Fixed `mj_resetData` zeroing `ctrl` while leaving `qpos` non-zero, causing position actuators to pull joints toward 0 during idle `mj_step` loops

### Changed

- Updated README to document rope-grasp functionality and new modules

## [2026-06-08]

### Changed

- **Gripper driver**: Replaced tendon-based `general` actuator with two independent `position` actuators (`kp=100, kv=10`) for symmetric finger control
- **Contact**: Added soft contact parameters (`solref`, `solimp`) to finger collision geoms; added `<exclude>` for finger-finger contact
- **Simulation script**: Updated `simulate_fr3.py` with dual-actuator control (`ctrl[7]`, `ctrl[8]`), finger distance measurement, and green sphere visualization sites

### Removed

- Tendon mechanism (`split` tendon with `coef=0.5`) — caused asymmetric finger movement
- Equality constraint (`joint` equality) — redundant with tendon, caused solver conflicts
- Development planning docs (`docs/superpowers/`)

### Added

- `.gitignore` for Python/IDE/OS artifacts
- Green sphere `<site>` elements on both fingertips for distance visualization
- Real-time finger distance and joint position printing in simulation

## [2025-07-21]

- Added the fr3_v2 meshes, xml, etc.
