"""Corrections for the Isaac Sim MJCF importer output, derived from the MJCF itself.

Findings (docs/mjcf_import_spike.md, importer 3.13.0 / mujoco-usd-converter 0.6.1):
1. Angular drive gains are written in N*m/rad into UsdPhysics fields that are per degree -> x180/pi too stiff.
2. Joint armature is only written as ``newton:armature``; PhysX reads ``physxJoint:armature`` -> 0.
3. Passive joint damping is only written as ``newton:damping``; PhysX joints have no passive damping field.
   Position targets are the only command (target velocity is always 0), so passive damping b is folded into
   the drive damping: kd_drive = kd_servo + b.
4. A position servo on a fixed tendon (the Panda gripper) is not converted -> fingers have no drive.

``expected_drives`` is numpy-only (usable in tests); ``apply_fixups`` needs pxr.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from ..kinematics.mjcf import MjcfModel

DEG_PER_RAD = 180.0 / math.pi


@dataclass(frozen=True)
class DriveSpec:
    joint: str
    kind: str  # "angular" | "linear"
    stiffness: float  # SI: N*m/rad or N/m
    damping: float  # SI: N*m*s/rad or N*s/m, servo kd + passive joint damping
    servo_damping: float  # kd of the servo alone
    passive_damping: float  # MJCF joint damping folded into ``damping``
    max_force: float | None  # N*m or N
    armature: float  # kg*m^2 or kg
    source: str

    def usd_values(self) -> dict:
        """Values as UsdPhysics expects them (angular drive gains per degree)."""
        scale = 1.0 / DEG_PER_RAD if self.kind == "angular" else 1.0
        return {"stiffness": self.stiffness * scale, "damping": self.damping * scale, "maxForce": self.max_force}


def expected_drives(model: MjcfModel) -> dict[str, DriveSpec]:
    """Joint drive each MJCF position servo implies.

    A servo on a fixed tendon L = sum(c_i q_i) is split over its joints assuming they move together (the MJCF
    couples them with an equality constraint): joint i sees stiffness c_i * kp * sum(c), force limit c_i * F_max.
    The joint's passive damping is added to the drive damping (finding 3).
    """
    joints = {j.name: j for j in model.joints}
    tendons = {t.name: t for t in model.tendons}
    out: dict[str, DriveSpec] = {}
    for a in model.actuators:
        gains = a.position_gains()
        if gains is None:
            continue
        kp, kd = gains
        fmax = max(abs(a.forcerange[0]), abs(a.forcerange[1])) if a.forcerange else None
        if a.target_type == "joint":
            j = joints[a.target]
            out[j.name] = DriveSpec(j.name, "angular" if j.type == "hinge" else "linear", kp, kd + j.damping, kd,
                                    j.damping, fmax, j.armature, f"actuator {a.name}")
        else:
            t = tendons[a.target]
            csum = sum(c for _, c in t.joints)
            for jn, c in t.joints:
                j = joints[jn]
                kd_share = c * kd * csum
                out[jn] = DriveSpec(jn, "angular" if j.type == "hinge" else "linear", c * kp * csum,
                                    kd_share + j.damping, kd_share, j.damping,
                                    None if fmax is None else abs(c) * fmax, j.armature,
                                    f"actuator {a.name} on tendon {t.name} (coef {c})")
    return out


def apply_fixups(stage, robot_root: str, model: MjcfModel) -> list[dict]:
    """Author the expected drives and armature on every revolute/prismatic joint under ``robot_root``."""
    from pxr import Sdf, Usd, UsdPhysics

    drives = expected_drives(model)
    changes = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_root)):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind = "angular"
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind = "linear"
        else:
            continue
        spec = drives.get(prim.GetName())
        if spec is None:
            continue
        if spec.kind != kind:
            raise ValueError(f"{prim.GetPath()}: USD joint is {kind}, MJCF says {spec.kind}")
        drive = UsdPhysics.DriveAPI.Apply(prim, kind)
        before = {"stiffness": drive.GetStiffnessAttr().Get(), "damping": drive.GetDampingAttr().Get(),
                  "maxForce": drive.GetMaxForceAttr().Get(),
                  "armature": prim.GetAttribute("physxJoint:armature").Get()
                  if prim.HasAttribute("physxJoint:armature") else None}
        target = spec.usd_values()
        drive.CreateStiffnessAttr().Set(target["stiffness"])
        drive.CreateDampingAttr().Set(target["damping"])
        if target["maxForce"] is not None:
            drive.CreateMaxForceAttr().Set(target["maxForce"])
        drive.CreateTypeAttr().Set("force")
        prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(spec.armature)
        changes.append({"joint": spec.joint, "before": before, "after": {**target, "armature": spec.armature},
                        "spec": asdict(spec)})
    missing = sorted(set(drives) - {c["joint"] for c in changes})
    if missing:
        raise ValueError(f"joints with an MJCF servo but no USD joint: {missing}")
    return changes
