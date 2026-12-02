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
from xsim_bench.perception.camera import DEFAULT_CAMERA, CameraSpec  # noqa: E402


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


def compare_camera_params(spec: CameraSpec, observed: dict[str, float | None], prim_path: str = "/World/Camera") -> list[AuditRow]:
    """Compare authored USD camera intrinsics & clipping range against ``CameraSpec``."""
    checks = (
        ("focalLength_mm", spec.usd_focal_length_mm(), observed.get("focalLength")),
        ("horizontalAperture_mm", spec.horizontal_aperture_mm, observed.get("horizontalAperture")),
        ("clippingRange_near_m", 0.05, observed.get("clippingNear")),
    )
    return [
        AuditRow(
            joint=prim_path,
            kind="camera",
            field=field,
            expected=float(exp),
            actual=None if act is None else float(act),
            status=_close(exp, act, rel_tol=1e-3),
        )
        for field, exp, act in checks
    ]


def compare_collision_material(
    prim_path: str,
    has_collision: bool,
    observed_mat: dict[str, float | None],
    expected_friction: float = 1.0,
) -> list[AuditRow]:
    """Check CollisionAPI presence and bound UsdPhysics.MaterialAPI friction/restitution."""
    rows = [
        AuditRow(
            joint=prim_path,
            kind="collision",
            field="hasCollisionAPI",
            expected=1.0,
            actual=1.0 if has_collision else 0.0,
            status="match" if has_collision else "missing",
        ),
        AuditRow(
            joint=prim_path,
            kind="material",
            field="staticFriction",
            expected=float(expected_friction),
            actual=observed_mat.get("staticFriction"),
            status=_close(expected_friction, observed_mat.get("staticFriction"), rel_tol=1e-3),
        ),
        AuditRow(
            joint=prim_path,
            kind="material",
            field="dynamicFriction",
            expected=float(expected_friction),
            actual=observed_mat.get("dynamicFriction"),
            status=_close(expected_friction, observed_mat.get("dynamicFriction"), rel_tol=1e-3),
        ),
        AuditRow(
            joint=prim_path,
            kind="material",
            field="restitution",
            expected=0.0,
            actual=observed_mat.get("restitution"),
            status=_close(0.0, observed_mat.get("restitution"), rel_tol=1e-3),
        ),
    ]
    return rows


def audit_cameras(stage: Any, expected_cameras: dict[str, CameraSpec] | None = None) -> list[AuditRow]:
    """Audit UsdGeom.Camera prims against expected CameraSpec intrinsics and near clipping."""
    from pxr import UsdGeom

    targets = expected_cameras or {"/Replicator/Camera_Xform/Camera": DEFAULT_CAMERA}
    rows: list[AuditRow] = []
    for path, spec in targets.items():
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
            rows.extend(compare_camera_params(spec, {}, prim_path=path))
            continue
        cam = UsdGeom.Camera(prim)
        clip = cam.GetClippingRangeAttr().Get()
        obs = {
            "focalLength": cam.GetFocalLengthAttr().Get(),
            "horizontalAperture": cam.GetHorizontalApertureAttr().Get(),
            "clippingNear": float(clip[0]) if clip is not None else None,
        }
        rows.extend(compare_camera_params(spec, obs, prim_path=path))
    return rows


def audit_collisions(stage: Any, prim_paths: list[str], expected_friction: float = 1.0) -> list[AuditRow]:
    """Audit CollisionAPI + bound UsdPhysics.MaterialAPI on target scene prims."""
    from pxr import UsdPhysics, UsdShade

    rows: list[AuditRow] = []
    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            rows.extend(compare_collision_material(path, False, {}, expected_friction))
            continue
        has_col = prim.HasAPI(UsdPhysics.CollisionAPI)
        mat_obs: dict[str, float | None] = {}
        if prim.HasAPI(UsdShade.MaterialBindingAPI):
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                api = UsdPhysics.MaterialAPI(mat.GetPrim())
                mat_obs = {
                    "staticFriction": api.GetStaticFrictionAttr().Get(),
                    "dynamicFriction": api.GetDynamicFrictionAttr().Get(),
                    "restitution": api.GetRestitutionAttr().Get(),
                }
        rows.extend(compare_collision_material(path, has_col, mat_obs, expected_friction))
    return rows


def audit_full_stage(
    stage: Any,
    robot_root: str,
    model: MjcfModel,
    expected_cameras: dict[str, CameraSpec] | None = None,
    collision_roots: list[str] | None = None,
    expected_friction: float = 1.0,
) -> dict[str, Any]:
    """Combined v2 stage audit covering articulation drives, cameras, and collisions/materials."""
    joints = audit_stage(stage, robot_root, model)
    cam_rows = audit_cameras(stage, expected_cameras)
    col_rows = audit_collisions(stage, collision_roots or ["/World/floor", "/World/cube"], expected_friction)
    all_rows = list(joints.rows) + cam_rows + col_rows
    matches = sum(1 for r in all_rows if r.status == "match")
    mismatches = sum(1 for r in all_rows if r.status != "match")
    return {
        "schema": "xsim-auditor/v2",
        "robot_root": robot_root,
        "mjcf_path": str(model.path),
        "total": len(all_rows),
        "matches": matches,
        "mismatches": mismatches,
        "sections": {
            "joints": {"total": len(joints.rows), "matches": joints.matches, "mismatches": joints.mismatches},
            "cameras": {
                "total": len(cam_rows),
                "matches": sum(1 for r in cam_rows if r.status == "match"),
                "mismatches": sum(1 for r in cam_rows if r.status != "match"),
            },
            "collisions_materials": {
                "total": len(col_rows),
                "matches": sum(1 for r in col_rows if r.status == "match"),
                "mismatches": sum(1 for r in col_rows if r.status != "match"),
            },
        },
        "rows": [r.to_dict() for r in all_rows],
    }
