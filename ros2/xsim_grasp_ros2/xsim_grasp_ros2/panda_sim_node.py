from __future__ import annotations

import json
import threading
from typing import Sequence

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from xsim_bench.backends.mujoco_backend import MujocoBackend
from xsim_bench.kinematics import KinematicTree, load_mjcf
from xsim_bench.robot import ARM_JOINTS, FINGER_JOINTS, HOME_Q, PANDA_MJCF, TCP_BODY, TCP_OFFSET
from xsim_bench.task import TaskSpec

ALL_JOINTS = list(ARM_JOINTS + FINGER_JOINTS)


class PandaSimNode(Node):
    """ROS 2 Jazzy node wrapping the MuJoCo Menagerie Panda backend and FollowJointTrajectory action."""

    def __init__(self) -> None:
        super().__init__("panda_sim_node")
        self.declare_parameter("cube_x", 0.50)
        self.declare_parameter("cube_y", 0.00)
        self.declare_parameter("cube_yaw", 0.00)
        self.declare_parameter("publish_hz", 20.0)

        self.spec = TaskSpec()
        self.backend = MujocoBackend(self.spec)
        self.tree = KinematicTree(load_mjcf(PANDA_MJCF))
        self.lock = threading.Lock()

        cube_pose = (
            float(self.get_parameter("cube_x").value),
            float(self.get_parameter("cube_y").value),
            float(self.get_parameter("cube_yaw").value),
        )
        self.last_target = HOME_Q.copy()
        self.backend.reset(cube_pose, HOME_Q.copy())

        self.cb_group = ReentrantCallbackGroup()
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.cube_pub = self.create_publisher(PoseStamped, "/cube_pose", 10)

        self.action_server = ActionServer(
            self,
            FollowJointTrajectory,
            "/panda_arm_controller/follow_joint_trajectory",
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        publish_hz = float(self.get_parameter("publish_hz").value)
        period = 1.0 / publish_hz if publish_hz > 0.0 else 0.05
        self.timer = self.create_timer(period, self.publish_state, callback_group=self.cb_group)
        self.get_logger().info(f"PandaSimNode ready (MuJoCo {self.backend.versions()['mujoco']})")

    def goal_callback(self, goal_request: FollowJointTrajectory.Goal) -> GoalResponse:
        if not goal_request.trajectory.points or not goal_request.trajectory.joint_names:
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def cancel_callback(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _publish_state_locked(self) -> None:
        state = self.backend.state()
        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.name = ALL_JOINTS
        js.position = [float(v) for v in state.q]
        self.joint_pub.publish(js)

        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = "link0"
        pose.pose.position.x = float(state.cube_pos[0])
        pose.pose.position.y = float(state.cube_pos[1])
        pose.pose.position.z = float(state.cube_pos[2])
        # MuJoCo stores quat as (w, x, y, z); ROS geometry_msgs uses (x, y, z, w).
        pose.pose.orientation.w = float(state.cube_quat[0])
        pose.pose.orientation.x = float(state.cube_quat[1])
        pose.pose.orientation.y = float(state.cube_quat[2])
        pose.pose.orientation.z = float(state.cube_quat[3])
        self.cube_pub.publish(pose)

    def publish_state(self) -> None:
        with self.lock:
            self._publish_state_locked()

    def _map_point(self, joint_names: Sequence[str], pt: JointTrajectoryPoint, base_q: np.ndarray) -> np.ndarray:
        target = base_q.copy()
        for idx, name in enumerate(joint_names):
            if name in ALL_JOINTS and idx < len(pt.positions):
                target[ALL_JOINTS.index(name)] = float(pt.positions[idx])
        return target

    def execute_callback(self, goal_handle) -> FollowJointTrajectory.Result:
        traj = goal_handle.request.trajectory
        result = FollowJointTrajectory.Result()
        feedback = FollowJointTrajectory.Feedback()
        feedback.joint_names = list(traj.joint_names)

        cube_pose = (
            float(self.get_parameter("cube_x").value),
            float(self.get_parameter("cube_y").value),
            float(self.get_parameter("cube_yaw").value),
        )

        with self.lock:
            self.backend.reset(cube_pose, HOME_Q.copy())
            self.last_target = HOME_Q.copy()
            self._publish_state_locked()

        for step_idx, pt in enumerate(traj.points):
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                result.error_string = json.dumps({"canceled": True})
                return result

            with self.lock:
                q_cmd = self._map_point(traj.joint_names, pt, self.last_target)
                self.last_target = q_cmd
                self.backend.step(q_cmd)
                state = self.backend.state()
                if step_idx % 10 == 0 or step_idx + 1 == len(traj.points):
                    self._publish_state_locked()

            if step_idx % 10 == 0 or step_idx + 1 == len(traj.points):
                actual_subset = [float(state.q[ALL_JOINTS.index(n)]) for n in traj.joint_names if n in ALL_JOINTS]
                desired_subset = [float(v) for v in pt.positions[: len(actual_subset)]]
                feedback.header.stamp = self.get_clock().now().to_msg()
                feedback.desired.positions = desired_subset
                feedback.actual.positions = actual_subset
                feedback.error.positions = [d - a for d, a in zip(desired_subset, actual_subset)]
                goal_handle.publish_feedback(feedback)

        with self.lock:
            final_state = self.backend.state()
            diverged = self.backend.diverged()

        fk_res = self.tree.forward(final_state.q)
        tcp_pos, _ = self.tree.frame(fk_res, TCP_BODY, TCP_OFFSET)
        cube_z = float(final_state.cube_pos[2])
        lifted = (cube_z - self.spec.cube_half) >= self.spec.success_height
        tcp_err = float(np.linalg.norm(tcp_pos - final_state.cube_pos))
        success = (not diverged) and lifted and (tcp_err < self.spec.success_radius)

        summary = {
            "success": bool(success),
            "lifted": bool(lifted),
            "cube_z": round(cube_z, 5),
            "tcp_err_m": round(tcp_err, 5),
            "diverged": bool(diverged),
            "steps": len(traj.points),
        }
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        result.error_string = json.dumps(summary)
        goal_handle.succeed()
        return result


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PandaSimNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
