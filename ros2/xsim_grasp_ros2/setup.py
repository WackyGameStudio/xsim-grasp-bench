from glob import glob
from setuptools import find_packages, setup

package_name = "xsim_grasp_ros2"

setup(
    name=package_name,
    version="1.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/urdf", glob("urdf/*.urdf")),
        (f"share/{package_name}/config/moveit", glob("config/moveit/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Park Geunyeong",
    maintainer_email="wackyky@gmail.com",
    description="ROS 2 Jazzy FollowJointTrajectory action server and grasp client for xsim-grasp-bench.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "panda_sim_node = xsim_grasp_ros2.panda_sim_node:main",
            "grasp_client_node = xsim_grasp_ros2.grasp_client_node:main",
        ],
    },
)
