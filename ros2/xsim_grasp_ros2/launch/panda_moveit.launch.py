from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import yaml


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory("xsim_grasp_ros2"))
    urdf_text = (pkg_share / "urdf" / "panda.urdf").read_text(encoding="utf-8")
    srdf_text = (pkg_share / "config" / "moveit" / "panda.srdf").read_text(encoding="utf-8")
    kinematics_cfg = yaml.safe_load((pkg_share / "config" / "moveit" / "kinematics.yaml").read_text(encoding="utf-8"))
    ompl_cfg = yaml.safe_load((pkg_share / "config" / "moveit" / "ompl_planning.yaml").read_text(encoding="utf-8"))
    controllers_cfg = yaml.safe_load((pkg_share / "config" / "moveit" / "moveit_controllers.yaml").read_text(encoding="utf-8"))
    limits_cfg = yaml.safe_load((pkg_share / "config" / "moveit" / "joint_limits.yaml").read_text(encoding="utf-8"))

    moveit_params = [
        {"robot_description": urdf_text},
        {"robot_description_semantic": srdf_text},
        {"robot_description_kinematics": kinematics_cfg},
        {"robot_description_planning": limits_cfg},
        ompl_cfg,
        controllers_cfg,
    ]

    return LaunchDescription([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": urdf_text}],
        ),
        Node(
            package="xsim_grasp_ros2",
            executable="panda_sim_node",
            output="screen",
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            output="screen",
            parameters=moveit_params,
        ),
    ])
