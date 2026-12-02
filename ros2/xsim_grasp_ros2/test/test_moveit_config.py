from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_moveit_srdf_and_controllers_match_urdf() -> None:
    urdf_root = ET.parse(PKG_ROOT / "urdf" / "panda.urdf").getroot()
    urdf_links = {el.attrib["name"] for el in urdf_root.findall("link")}
    urdf_joints = {el.attrib["name"] for el in urdf_root.findall("joint")}

    for name in ("link0", "link7", "hand", "tcp", "overhead_camera_link", "overhead_camera_optical_frame"):
        assert name in urdf_links

    srdf_root = ET.parse(PKG_ROOT / "config" / "moveit" / "panda.srdf").getroot()
    groups = {g.attrib["name"]: g for g in srdf_root.findall("group")}
    assert {"panda_arm", "hand", "panda_arm_hand"}.issubset(groups)

    chain = groups["panda_arm"].find("chain")
    assert chain.attrib["base_link"] == "link0"
    assert chain.attrib["tip_link"] == "tcp"

    controllers = yaml.safe_load((PKG_ROOT / "config" / "moveit" / "moveit_controllers.yaml").read_text(encoding="utf-8"))
    mgr = controllers["moveit_simple_controller_manager"]
    assert "panda_arm_controller" in mgr["controller_names"]
    arm_ctrl = mgr["panda_arm_controller"]
    assert arm_ctrl["type"] == "FollowJointTrajectory"
    assert arm_ctrl["action_ns"] == "follow_joint_trajectory"
    for j in arm_ctrl["joints"]:
        assert j in urdf_joints

    limits = yaml.safe_load((PKG_ROOT / "config" / "moveit" / "joint_limits.yaml").read_text(encoding="utf-8"))["joint_limits"]
    for j in arm_ctrl["joints"]:
        assert j in limits and limits[j]["has_velocity_limits"]
