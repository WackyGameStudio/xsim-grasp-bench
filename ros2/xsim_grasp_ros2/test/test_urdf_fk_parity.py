from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from xsim_bench.kinematics import KinematicTree, load_mjcf
from xsim_bench.robot import HOME_Q, PANDA_MJCF


def _rpy_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    x, y, z = a
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _urdf_fk(urdf_path: Path, q_by_name: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    root = ET.parse(urdf_path).getroot()
    children_of: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent").attrib["link"]
        children_of.setdefault(parent, []).append(joint)

    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "link0": (np.zeros(3), np.eye(3)),
    }
    stack = ["link0"]
    while stack:
        parent_link = stack.pop()
        p_pos, p_rot = poses[parent_link]
        for joint in children_of.get(parent_link, []):
            child_link = joint.find("child").attrib["link"]
            origin = joint.find("origin")
            xyz = np.array([float(v) for v in origin.attrib.get("xyz", "0 0 0").split()])
            rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()]
            r_orig = _rpy_to_mat(*rpy)

            jtype = joint.attrib["type"]
            q = q_by_name.get(joint.attrib["name"], 0.0)
            axis_el = joint.find("axis")
            axis = np.array([float(v) for v in axis_el.attrib["xyz"].split()]) if axis_el is not None else np.array([0.0, 0.0, 1.0])

            pos = p_pos + p_rot @ xyz
            rot = p_rot @ r_orig
            if jtype == "revolute":
                rot = rot @ _rot_axis_angle(axis, q)
            elif jtype == "prismatic":
                pos = pos + rot @ (axis * q)
            poses[child_link] = (pos, rot)
            stack.append(child_link)
    return poses


def test_urdf_matches_mjcf_fk_across_random_configs() -> None:
    urdf_path = Path(__file__).resolve().parents[1] / "urdf" / "panda.urdf"
    model = load_mjcf(PANDA_MJCF)
    tree = KinematicTree(model)
    rng = np.random.default_rng(42)

    lows = np.array([j.range[0] for j in model.joints])
    highs = np.array([j.range[1] for j in model.joints])

    for i in range(20):
        q = HOME_Q.copy() if i == 0 else rng.uniform(lows, highs)
        fk_mjcf = tree.forward(q)
        q_map = dict(zip(model.joint_names, q))
        fk_urdf = _urdf_fk(urdf_path, q_map)

        for body_name in model.body_names:
            idx = model.body_index(body_name)
            p_m, r_m = fk_mjcf.pos[idx], fk_mjcf.rot[idx]
            p_u, r_u = fk_urdf[body_name]
            assert np.max(np.abs(p_m - p_u)) < 1e-6, f"{body_name} pos mismatch"
            assert np.max(np.abs(r_m - r_u)) < 1e-6, f"{body_name} rot mismatch"

        tcp_m, _ = tree.frame(fk_mjcf, "hand", np.array([0.0, 0.0, 0.1034]))
        tcp_u = fk_urdf["tcp"][0]
        assert np.max(np.abs(tcp_m - tcp_u)) < 1e-6
