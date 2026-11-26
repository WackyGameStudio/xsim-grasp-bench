"""Minimal MJCF reader for tree kinematics and mass properties.

Written from the MJCF format rules, not from a simulator API, so it can serve as an independent reference
for both MuJoCo and the USD produced by the Isaac Sim MJCF importer.

Supported subset (enough for the pinned Menagerie Panda; anything else raises instead of being guessed):
- ``<compiler angle=...>`` (radian / degree) for hinge ranges
- ``<default>`` class tree, ``class`` and ``childclass`` resolution
- ``<body pos quat>``
- ``<joint type="hinge|slide" axis pos range armature damping>`` (``ref`` must be 0)
- ``<inertial mass pos quat diaginertia|fullinertia>``
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..spatial import quat_normalize, quat_to_mat

_UNSUPPORTED_ORIENTATION = ("euler", "axisangle", "xyaxes", "zaxis")
_JOINT_TYPES = ("hinge", "slide")


@dataclass(frozen=True)
class Joint:
    name: str
    type: str  # "hinge" | "slide"
    axis: np.ndarray  # unit vector, body frame
    pos: np.ndarray  # anchor, body frame
    range: tuple[float, float] | None  # rad or m
    armature: float
    damping: float


@dataclass(frozen=True)
class Inertial:
    mass: float
    pos: np.ndarray  # COM, body frame
    inertia: np.ndarray  # 3x3 about the COM, body frame axes

    def principal_moments(self) -> np.ndarray:
        """Eigenvalues of the inertia tensor, ascending."""
        return np.linalg.eigvalsh(self.inertia)


@dataclass(frozen=True)
class Body:
    name: str
    parent: int  # index into MjcfModel.bodies, -1 = world
    pos: np.ndarray
    quat: np.ndarray  # unit (w, x, y, z)
    joints: tuple[Joint, ...]
    inertial: Inertial | None


@dataclass(frozen=True)
class FixedTendon:
    name: str
    joints: tuple[tuple[str, float], ...]  # (joint name, coefficient)


@dataclass(frozen=True)
class Actuator:
    name: str
    target_type: str  # "joint" | "tendon"
    target: str
    gainprm: tuple[float, float, float]
    biasprm: tuple[float, float, float]
    forcerange: tuple[float, float] | None
    ctrlrange: tuple[float, float] | None

    def position_gains(self) -> tuple[float, float] | None:
        """(kp, kd) when this is an affine position servo: gain=[kp,0,0], bias=[0,-kp,-kd]; else None.

        For tendon actuators kp is in the tendon's units (gainprm[0] may be rescaled by a ctrl remap, so kp is
        taken from the bias term).
        """
        g, b = self.gainprm, self.biasprm
        if b[0] == 0.0 and b[1] < 0.0 and b[2] <= 0.0 and g[1] == 0.0 and g[2] == 0.0:
            return -b[1], -b[2]
        return None


@dataclass(frozen=True)
class MjcfModel:
    path: Path
    name: str
    bodies: tuple[Body, ...]  # depth-first pre-order, same as MuJoCo body order (without world)
    tendons: tuple[FixedTendon, ...] = ()
    actuators: tuple[Actuator, ...] = ()
    joint_equalities: tuple[tuple[str, str], ...] = ()

    @property
    def joints(self) -> tuple[Joint, ...]:
        """All joints in MuJoCo qpos order."""
        return tuple(j for b in self.bodies for j in b.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def body_names(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.bodies)

    def body_index(self, name: str) -> int:
        for i, b in enumerate(self.bodies):
            if b.name == name:
                return i
        raise KeyError(name)


def _vec(text: str, n: int) -> np.ndarray:
    v = np.array([float(x) for x in text.split()], dtype=float)
    if v.shape != (n,):
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return v


def _parse_defaults(root: ET.Element) -> dict[str, dict[str, dict[str, str]]]:
    """Class name -> element tag -> attributes, with inheritance from the parent class applied."""
    classes: dict[str, dict[str, dict[str, str]]] = {}

    def visit(elem: ET.Element, inherited: dict[str, dict[str, str]], name: str) -> None:
        if name in classes:
            raise ValueError(f"duplicate default class {name!r}")
        attrs = {tag: dict(a) for tag, a in inherited.items()}
        for child in elem:
            if child.tag != "default":
                attrs.setdefault(child.tag, {}).update(child.attrib)
        classes[name] = attrs
        for child in elem:
            if child.tag == "default":
                child_name = child.get("class")
                if child_name is None:
                    raise ValueError("nested <default> needs a class name")
                visit(child, attrs, child_name)

    tops = root.findall("default")
    if len(tops) > 1:
        raise ValueError("more than one top-level <default>")
    if tops:
        visit(tops[0], {}, tops[0].get("class", "main"))
    classes.setdefault("main", {})
    return classes


def _resolve(elem: ET.Element, cls: str, classes: dict[str, dict[str, dict[str, str]]]) -> dict[str, str]:
    if cls not in classes:
        raise KeyError(f"unknown default class {cls!r}")
    out = dict(classes[cls].get(elem.tag, {}))
    out.update({k: v for k, v in elem.attrib.items() if k != "class"})
    return out


def _parse_inertial(elem: ET.Element) -> Inertial:
    mass = float(elem.get("mass"))
    pos = _vec(elem.get("pos", "0 0 0"), 3)
    if "fullinertia" in elem.attrib:
        if "quat" in elem.attrib or "diaginertia" in elem.attrib:
            raise ValueError("fullinertia cannot be combined with quat or diaginertia")
        ixx, iyy, izz, ixy, ixz, iyz = _vec(elem.get("fullinertia"), 6)
        inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    elif "diaginertia" in elem.attrib:
        R = quat_to_mat(_vec(elem.get("quat", "1 0 0 0"), 4))
        inertia = R @ np.diag(_vec(elem.get("diaginertia"), 3)) @ R.T
    else:
        raise ValueError("inertial needs diaginertia or fullinertia")
    return Inertial(mass=mass, pos=pos, inertia=inertia)


def load_mjcf(path: str | Path) -> MjcfModel:
    path = Path(path)
    root = ET.parse(path).getroot()
    if root.tag != "mujoco":
        raise ValueError(f"{path} is not an MJCF file")
    if root.find("include") is not None:
        raise NotImplementedError("<include> is not supported; load the robot file directly")

    compiler = root.find("compiler")
    angle = compiler.get("angle", "degree") if compiler is not None else "degree"
    if angle not in ("radian", "degree"):
        raise ValueError(f"unknown compiler angle {angle!r}")
    classes = _parse_defaults(root)

    bodies: list[Body] = []

    def visit_body(elem: ET.Element, parent: int, childclass: str) -> None:
        for key in _UNSUPPORTED_ORIENTATION:
            if key in elem.attrib:
                raise NotImplementedError(f"body orientation via {key!r} is not supported")
        cc = elem.get("childclass", childclass)
        joints: list[Joint] = []
        inertial: Inertial | None = None
        for child in elem:
            if child.tag in ("freejoint",):
                raise NotImplementedError("free joints are not supported")
            if child.tag == "joint":
                a = _resolve(child, child.get("class", cc), classes)
                jtype = a.get("type", "hinge")
                if jtype not in _JOINT_TYPES:
                    raise NotImplementedError(f"joint type {jtype!r} is not supported")
                if float(a.get("ref", "0")) != 0.0:
                    raise NotImplementedError("non-zero joint ref is not supported")
                axis = _vec(a.get("axis", "0 0 1"), 3)
                axis = axis / np.linalg.norm(axis)
                rng = None
                if "range" in a and a.get("limited", "auto") != "false":
                    lo, hi = _vec(a["range"], 2)
                    if jtype == "hinge" and angle == "degree":
                        lo, hi = np.deg2rad(lo), np.deg2rad(hi)
                    rng = (float(lo), float(hi))
                joints.append(
                    Joint(
                        name=a["name"],
                        type=jtype,
                        axis=axis,
                        pos=_vec(a.get("pos", "0 0 0"), 3),
                        range=rng,
                        armature=float(a.get("armature", "0")),
                        damping=float(a.get("damping", "0")),
                    )
                )
            elif child.tag == "inertial":
                inertial = _parse_inertial(child)
        index = len(bodies)
        bodies.append(
            Body(
                name=elem.get("name", f"body{index}"),
                parent=parent,
                pos=_vec(elem.get("pos", "0 0 0"), 3),
                quat=quat_normalize(_vec(elem.get("quat", "1 0 0 0"), 4)),
                joints=tuple(joints),
                inertial=inertial,
            )
        )
        for child in elem:
            if child.tag == "body":
                visit_body(child, index, cc)

    world = root.find("worldbody")
    if world is None:
        raise ValueError("missing <worldbody>")
    for child in world:
        if child.tag == "body":
            visit_body(child, -1, "main")

    tendons = []
    for t in root.findall("tendon/fixed"):
        tendons.append(FixedTendon(name=t.get("name"),
                                   joints=tuple((j.get("joint"), float(j.get("coef", "1"))) for j in t.findall("joint"))))
    actuators = []
    for a_el in root.findall("actuator/*"):
        if a_el.tag != "general":
            raise NotImplementedError(f"actuator <{a_el.tag}> is not supported (only <general>)")
        a = _resolve(a_el, a_el.get("class", "main"), classes)
        if "joint" in a:
            ttype, target = "joint", a["joint"]
        elif "tendon" in a:
            ttype, target = "tendon", a["tendon"]
        else:
            raise NotImplementedError("actuator transmission must be a joint or a fixed tendon")

        def prm(key: str, default: str) -> tuple[float, float, float]:
            v = [float(x) for x in a.get(key, default).split()] + [0.0, 0.0, 0.0]
            return (v[0], v[1], v[2])

        def rng(key: str):
            return tuple(float(x) for x in a[key].split()) if key in a else None

        actuators.append(Actuator(name=a.get("name", f"actuator{len(actuators)}"), target_type=ttype, target=target,
                                  gainprm=prm("gainprm", "1"), biasprm=prm("biasprm", "0"),
                                  forcerange=rng("forcerange"), ctrlrange=rng("ctrlrange")))
    equalities = tuple((e.get("joint1"), e.get("joint2")) for e in root.findall("equality/joint"))
    return MjcfModel(path=path, name=root.get("model", path.stem), bodies=tuple(bodies), tendons=tuple(tendons),
                     actuators=tuple(actuators), joint_equalities=equalities)
