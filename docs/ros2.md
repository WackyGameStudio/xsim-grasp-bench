# ROS 2 Jazzy Integration (`xsim_grasp_ros2`)

`ros2/xsim_grasp_ros2` exposes the pinned Menagerie Franka Panda MuJoCo backend and DLS IK grasp planner over standard ROS 2 Jazzy interfaces (`robot_state_publisher`, URDF, `/joint_states`, `/tf`, `control_msgs/action/FollowJointTrajectory`).

## Components
- `urdf/panda.urdf` — Kinematic URDF matching `assets/franka_emika_panda/panda.xml` (verified against `KinematicTree.forward` within `1e-6 m` across 20 random configurations in `test_urdf_fk_parity.py`).
- `panda_sim_node` — Runs `MujocoBackend`, publishes `/joint_states` (`sensor_msgs/JointState`, 7 arm + 2 finger joints) and `/cube_pose` (`geometry_msgs/PoseStamped`), and serves `/panda_arm_controller/follow_joint_trajectory`.
- `grasp_client_node` — Plans 9-DOF grasp trajectories with `xsim_bench.control.grasp.plan_grasp` (DLS IK + min-jerk timing) and executes them via `FollowJointTrajectory`.
- `launch/panda_grasp.launch.py` — Launches `robot_state_publisher`, `panda_sim_node`, and `grasp_client_node`.

## Build & Test (Ubuntu 24.04 / ROS 2 Jazzy)

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m pip install --break-system-packages --no-deps -e .
mkdir -p ~/ros2_xsim_ws && cd ~/ros2_xsim_ws
colcon build --base-paths /path/to/xsim-grasp-bench/ros2 --packages-select xsim_grasp_ros2 --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
colcon test --base-paths /path/to/xsim-grasp-bench/ros2 --packages-select xsim_grasp_ros2 --event-handlers console_direct+
colcon test-result --verbose
```

![ROS 2 Jazzy FollowJointTrajectory grasp replay in MuJoCo](media/ros2_panda_grasp.gif)

Verification summary: [results/ros2/e2e_summary.md](../results/ros2/e2e_summary.md).
