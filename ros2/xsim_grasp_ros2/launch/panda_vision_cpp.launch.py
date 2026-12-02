from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory("xsim_grasp_ros2"))
    urdf_text = (pkg_share / "urdf" / "panda.urdf").read_text(encoding="utf-8")

    cube_x = LaunchConfiguration("cube_x")
    cube_y = LaunchConfiguration("cube_y")
    cube_yaw = LaunchConfiguration("cube_yaw")

    return LaunchDescription([
        DeclareLaunchArgument("cube_x", default_value="0.50"),
        DeclareLaunchArgument("cube_y", default_value="-0.08"),
        DeclareLaunchArgument("cube_yaw", default_value="0.30"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": urdf_text}],
        ),
        Node(
            package="xsim_grasp_ros2",
            executable="panda_sim_node",
            name="panda_sim_node",
            output="screen",
            parameters=[{
                "cube_x": cube_x,
                "cube_y": cube_y,
                "cube_yaw": cube_yaw,
                "publish_camera": True,
            }],
        ),
        Node(
            package="xsim_grasp_cpp",
            executable="trajectory_controller_node",
            name="trajectory_controller_node",
            output="screen",
            parameters=[{"auto_dispatch": True, "control_rate_hz": 200.0}],
        ),
    ])
