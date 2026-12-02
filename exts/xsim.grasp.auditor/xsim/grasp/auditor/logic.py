"""Stage audit & fixup logic for xsim.grasp.auditor (reuses xsim_bench.isaac.fixups)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
from typing import Any


def ensure_xsim_bench_on_path() -> None:
    """Allow importing xsim_bench when loaded directly inside Isaac Sim Kit."""
    repo_src = Path(__file__).resolve().parents[5] / "src"
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))


ensure_xsim_bench_on_path()

from xsim_bench.isaac.fixups import DriveSpec, apply_fixups, expected_drives  # noqa: E402
from xsim_bench.kinematics.mjcf import MjcfModel, load_mjcf  # noqa: E402


@dataclass(frozen=True)
class AuditRow:
    joint: str
    kind: str
    field: str
    expected: float | None
    actual: float | None
    status: str  # "match" | "mismatch" | "missing"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditReport:
    robot_root: str
    mjcf_path: str
    rows: tuple[AuditRow, ...]

    @property
    def matches(self) -> int:
        return sum(1 for r in self.rows if r.status == "match")

    @property
    def mismatches(self) -> int:
        return sum(1 for r in self.rows if r.status != "match")

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_root": self.robot_root,
            "mjcf_path": self.mjcf_path,
            "total": len(self.rows),
            "matches": self.matches,
            "mismatches": self.mismatches,
            "rows": [r.to_dict() for r in self.rows],
        }


def _close(expected: float | None, actual: float | None, rel_tol: float = 1e-4) -> str:
    if expected is None and actual is None:
        return "match"
    if actual is None:
        return "missing"
    if expected is None:
        return "mismatch" if math.isfinite(float(actual)) else "match"
    if math.isclose(float(expected), float(actual), rel_tol=rel_tol, abs_tol=1e-7):
        return "match"
    return "mismatch"


def compare_joint_drive(spec: DriveSpec, observed: dict[str, float | None]) -> list[AuditRow]:
    """Compare one USD joint's authored drive/armature values against its MJCF DriveSpec."""
    target = spec.usd_values()
    checks = (
        ("stiffness", target["stiffness"], observed.get("stiffness")),
        ("damping", target["damping"], observed.get("damping")),
        ("maxForce", target["maxForce"], observed.get("maxForce")),
        ("armature", spec.armature, observed.get("armature")),
    )
    return [
        AuditRow(
            joint=spec.joint,
            kind=spec.kind,
            field=field,
            expected=None if exp is None else float(exp),
            actual=None if act is None else float(act),
            status=_close(exp, act),
        )
        for field, exp, act in checks
    ]


def audit_stage(stage: Any, robot_root: str, model: MjcfModel) -> AuditReport:
    """Inspect all revolute/prismatic joints under ``robot_root`` in a USD stage."""
    from pxr import Usd, UsdPhysics

    drives = expected_drives(model)
    observed_by_joint: dict[str, dict[str, float | None]] = {}

    root_prim = stage.GetPrimAtPath(robot_root)
    if not root_prim or not root_prim.IsValid():
        raise ValueError(f"USD robot root not found: {robot_root}")

    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind = "angular"
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind = "linear"
        else:
            continue
        name = prim.GetName()
        if name not in drives:
            continue
        has_drive = prim.HasAPI(UsdPhysics.DriveAPI, kind)
        drive = UsdPhysics.DriveAPI(prim, kind) if has_drive else None
        arm_attr = prim.GetAttribute("physxJoint:armature")
        observed_by_joint[name] = {
            "stiffness": drive.GetStiffnessAttr().Get() if drive and drive.GetStiffnessAttr().HasAuthoredValue() else None,
            "damping": drive.GetDampingAttr().Get() if drive and drive.GetDampingAttr().HasAuthoredValue() else None,
            "maxForce": drive.GetMaxForceAttr().Get() if drive and drive.GetMaxForceAttr().HasAuthoredValue() else None,
            "armature": arm_attr.Get() if arm_attr and arm_attr.HasAuthoredValue() else None,
        }

    rows: list[AuditRow] = []
    for joint_name, spec in drives.items():
        observed = observed_by_joint.get(joint_name, {})
        rows.extend(compare_joint_drive(spec, observed))

    return AuditReport(robot_root=robot_root, mjcf_path=str(model.path), rows=tuple(rows))


def apply_stage_fixups(stage: Any, robot_root: str, mjcf_path: Path | str) -> dict[str, Any]:
    """Audit -> apply MJCF-derived fixups -> re-audit, returning before/after reports."""
    model = load_mjcf(Path(mjcf_path))
    before = audit_stage(stage, robot_root, model)
    changes = apply_fixups(stage, robot_root, model)
    after = audit_stage(stage, robot_root, model)
    return {
        "before": before.to_dict(),
        "changes_count": len(changes),
        "after": after.to_dict(),
    }
