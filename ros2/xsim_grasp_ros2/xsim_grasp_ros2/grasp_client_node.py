from __future__ import annotations

import json

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from xsim_bench.control.grasp import plan_grasp
from xsim_bench.kinematics import KinematicTree, load_mjcf
from xsim_bench.robot import ARM_JOINTS, FINGER_JOINTS, PANDA_MJCF
from xsim_bench.task import TaskSpec

ALL_JOINTS = list(ARM_JOINTS + FINGER_JOINTS)


def build_trajectory(cube_pose: tuple[float, float, float]) -> tuple[JointTrajectory, dict]:
    spec = TaskSpec()
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    plan, info = plan_grasp(tree, spec, cube_pose)
    if plan is None:
        raise RuntimeError(f"IK grasp planning failed: {info}")

    traj = JointTrajectory()
    traj.joint_names = ALL_JOINTS
    for idx, q in enumerate(plan.q_targets):
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        t = (idx + 1) * plan.control_dt
        sec = int(t)
        nsec = int((t - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points.append(pt)
    return traj, info


class GraspClientNode(Node):
    """Action client generating DLS-IK grasp trajectories and dispatching FollowJointTrajectory."""

    def __init__(self) -> None:
        super().__init__("grasp_client_node")
        self.declare_parameter("cube_x", 0.50)
        self.declare_parameter("cube_y", 0.00)
        self.declare_parameter("cube_yaw", 0.00)
        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            "/panda_arm_controller/follow_joint_trajectory",
        )
        self.last_feedback = None

    def _on_feedback(self, fb_msg) -> None:
        self.last_feedback = fb_msg.feedback

    def run_grasp(self, timeout_sec: float = 15.0) -> dict:
        if not self.client.wait_for_server(timeout_sec=timeout_sec):
            raise TimeoutError("Timed out waiting for /panda_arm_controller/follow_joint_trajectory")

        cube_pose = (
            float(self.get_parameter("cube_x").value),
            float(self.get_parameter("cube_y").value),
            float(self.get_parameter("cube_yaw").value),
        )
        traj, _ = build_trajectory(cube_pose)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        send_future = self.client.send_goal_async(goal, feedback_callback=self._on_feedback)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=timeout_sec)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError("FollowJointTrajectory goal rejected")

        res_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future, timeout_sec=timeout_sec)
        wrapped = res_future.result()
        if wrapped is None:
            raise TimeoutError("Timed out waiting for FollowJointTrajectory result")

        summary = json.loads(wrapped.result.error_string)
        self.get_logger().info(f"Grasp result: {summary}")
        return summary


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspClientNode()
    try:
        summary = node.run_grasp()
        if not summary.get("success", False):
            raise SystemExit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
