# ROS 2 Jazzy Integration (`xsim_grasp_ros2` & `xsim_grasp_cpp`)

`ros2/xsim_grasp_ros2` and `ros2/xsim_grasp_cpp` expose the pinned Menagerie Franka Panda MuJoCo backend, RGB-D perception topics, C++20 200 Hz kinematics/trajectory controller, and MoveIt 2 configuration over standard ROS 2 Jazzy interfaces (`robot_state_publisher`, URDF/SRDF, `/joint_states`, `/tf`, `PointCloud2`, `control_msgs/action/FollowJointTrajectory`).

## Components
### `xsim_grasp_ros2` (`ament_python`)
- `urdf/panda.urdf` — Kinematic + collision URDF matching `assets/franka_emika_panda/panda.xml` (verified against `KinematicTree.forward` within `1e-6 m` across 20 random configurations in `test_urdf_fk_parity.py`), including `overhead_camera_link` / `overhead_camera_optical_frame`.
- `panda_sim_node` — Runs `MujocoBackend`, publishes `/joint_states` (`sensor_msgs/JointState`, 7 arm + 2 finger joints) and `/cube_pose` (`geometry_msgs/PoseStamped`), optionally renders MuJoCo RGB-D on a dedicated single-thread GLX/EGL worker to publish `/camera/camera_info` (`CameraInfo`), `/camera/points` (`PointCloud2`), and `/detected_object_pose` (`PoseStamped`), and serves `/panda_arm_controller/follow_joint_trajectory`.
- `grasp_client_node` — Plans 9-DOF grasp trajectories with `xsim_bench.control.grasp.plan_grasp` and executes them via `FollowJointTrajectory`.
- `config/moveit/` — MoveIt 2 configuration (`panda.srdf`, `kinematics.yaml`, `ompl_planning.yaml`, `moveit_controllers.yaml`, `joint_limits.yaml`) validated by `test_moveit_config.py`, plus `launch/panda_moveit.launch.py`.
- `launch/panda_vision_cpp.launch.py` — End-to-end Vision-to-C++ launch wiring `panda_sim_node(publish_camera:=true)` -> C++20 `trajectory_controller_node` -> `FollowJointTrajectory`.

### `xsim_grasp_cpp` (`ament_cmake`, C++20)
- `xsim_kinematics` — Zero-external-dependency C++20 Panda 7-DoF FK, 6x7 geometric Jacobian, and null-space DLS IK verified against Python `KinematicTree` golden vectors (`< 1e-12 m` in GoogleTest `test_kinematics_parity`).
- `trajectory_controller_node` — `rclcpp` 200 Hz controller subscribing to `/detected_object_pose`, planning 310-step trajectories in ~`0.49 ms`, and dispatching `FollowJointTrajectory` goals.
- `benchmark_ik` — Runs 1,000 seeded DLS IK solves (`p50 = 13.74 us`, `50,714 Hz`, `773.5x` faster than NumPy `10,629 us` / `86.5 Hz`).

## Build & Test (Ubuntu 24.04 / ROS 2 Jazzy)

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m pip install --break-system-packages --no-deps -e .
mkdir -p ~/ros2_xsim_ws && cd ~/ros2_xsim_ws
colcon build --base-paths /path/to/xsim-grasp-bench/ros2 --packages-select xsim_grasp_ros2 xsim_grasp_cpp --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
colcon test --base-paths /path/to/xsim-grasp-bench/ros2 --packages-select xsim_grasp_ros2 xsim_grasp_cpp --event-handlers console_direct+
colcon test-result --verbose
```

![ROS 2 Jazzy FollowJointTrajectory grasp replay in MuJoCo](media/ros2_panda_grasp.gif)

Verification summaries:
- [results/ros2/e2e_summary.md](../results/ros2/e2e_summary.md) (v1.1 Python Action + Bag)
- [results/ros2/v2_e2e_summary.md](../results/ros2/v2_e2e_summary.md) (v2.0 Vision + `PointCloud2` + C++20 Controller + MoveIt 2 Config + C1 Benchmark)
