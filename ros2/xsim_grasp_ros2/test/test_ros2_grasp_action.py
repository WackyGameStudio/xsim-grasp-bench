from __future__ import annotations

import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped

from xsim_grasp_ros2.grasp_client_node import GraspClientNode
from xsim_grasp_ros2.panda_sim_node import PandaSimNode


def test_follow_joint_trajectory_grasp_succeeds() -> None:
    rclpy.init()
    sim_node = PandaSimNode()
    sim_node.set_parameters([
        rclpy.parameter.Parameter("cube_x", rclpy.Parameter.Type.DOUBLE, 0.50),
        rclpy.parameter.Parameter("cube_y", rclpy.Parameter.Type.DOUBLE, 0.00),
        rclpy.parameter.Parameter("cube_yaw", rclpy.Parameter.Type.DOUBLE, 0.30),
    ])
    client_node = GraspClientNode()
    client_node.set_parameters([
        rclpy.parameter.Parameter("cube_x", rclpy.Parameter.Type.DOUBLE, 0.50),
        rclpy.parameter.Parameter("cube_y", rclpy.Parameter.Type.DOUBLE, 0.00),
        rclpy.parameter.Parameter("cube_yaw", rclpy.Parameter.Type.DOUBLE, 0.30),
    ])

    seen_js = []
    seen_cube = []
    sub_js = client_node.create_subscription(JointState, "/joint_states", lambda m: seen_js.append(m), 10)
    sub_cube = client_node.create_subscription(PoseStamped, "/cube_pose", lambda m: seen_cube.append(m), 10)

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(sim_node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        summary = client_node.run_grasp(timeout_sec=15.0)
        assert summary["success"] is True
        assert summary["lifted"] is True
        assert summary["cube_z"] >= 0.125
        assert summary["tcp_err_m"] < 0.020
        assert summary["diverged"] is False
        assert client_node.last_feedback is not None

        # Wait briefly for periodic state messages to arrive on client_node
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (not seen_js or not seen_cube):
            rclpy.spin_once(client_node, timeout_sec=0.05)
        assert len(seen_js) >= 1
        assert len(seen_js[0].position) == 9
        assert len(seen_cube) >= 1
    finally:
        client_node.destroy_subscription(sub_js)
        client_node.destroy_subscription(sub_cube)
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        client_node.destroy_node()
        sim_node.destroy_node()
        rclpy.shutdown()
