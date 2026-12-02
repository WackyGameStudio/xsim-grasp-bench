# ROS 2 Jazzy v2.0 Integration Summary (`xsim_grasp_ros2` + `xsim_grasp_cpp`)

- **Date:** 2026-12-02
- **Environment:** WSL2 Ubuntu 24.04.4 LTS, ROS 2 Jazzy Jalisco, C++20 (`g++` / `ament_cmake`), MuJoCo 3.12.0, `robot_state_publisher`
- **Automated Tests (`colcon test`):**
  - `xsim_grasp_cpp` (`test_kinematics_parity`, GoogleTest 3/3 PASSED):
    - `HomeFkMatchesPythonMjcfTree`: `< 1e-12 m` vs Python `KinematicTree`
    - `JacobianMatchesFiniteDifference`: `< 1e-6`
    - `DlsIkConvergesAndPlansGrasp`: 310-step trajectory convergence
  - `xsim_grasp_ros2` (`pytest` 3/3 PASSED):
    - `test_urdf_fk_parity.py`: `< 1e-6 m` / `rad` across 20 random configs (with collision primitives & camera optical frames)
    - `test_moveit_config.py`: SRDF (`panda_arm`, `hand`, `panda_arm_hand`), `moveit_controllers.yaml`, `joint_limits.yaml` parity
    - `test_ros2_grasp_action.py`: Full `FollowJointTrajectory` grasp action E2E
  - **Total:** `7 tests, 0 errors, 0 failures, 0 skipped`

## Live Vision-to-C++ E2E Launch (`panda_vision_cpp.launch.py`)
- **Flow:** `panda_sim_node` (`publish_camera:=true`, single-thread GLX context) -> `/camera/camera_info` + `/camera/points` (`PointCloud2`) + `/detected_object_pose` -> C++20 `trajectory_controller_node` (200 Hz) -> `/panda_arm_controller/follow_joint_trajectory`
- **Result (`cube_x=0.50, cube_y=-0.08, cube_yaw=0.30`):**
  - Vision detected pose: `(x=0.5000, y=-0.0800, yaw=0.299 rad)`
  - C++20 full 310-waypoint IK trajectory solve time: `0.486 ms`
  - Action outcome: `{"success": true, "lifted": true, "cube_z": 0.16881, "tcp_err_m": 0.00747, "diverged": false, "steps": 310}`
- **MCAP Bag Recording (`ros2 bag info /tmp/xsim_ros2_v2_bag`):**
  - Duration: `13.34 s`, Size: `304.9 KiB`, Total Messages: `537`
  - `/camera/camera_info`: 17 | `/camera/points`: 17 | `/detected_object_pose`: 17 | `/cube_pose`: 197 | `/joint_states`: 197 | `/tf`: 91 | `/tf_static`: 1

## C1 IK Latency Benchmark (`n = 1000`, `results/c1/summary.json`)
- **Python (NumPy):** `p50 = 10,629.3 us`, `mean = 11,561.2 us`, `p95 = 21,278.4 us`, `throughput = 86.5 Hz`
- **C++20 (`xsim_grasp_cpp`):** `p50 = 13.74 us`, `mean = 19.72 us`, `p95 = 25.51 us`, `throughput = 50,714.3 Hz`
- **Speedup:** `773.5x` (`p50`) / `586.3x` (`mean`)
