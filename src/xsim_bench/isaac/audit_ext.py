"""Headless verification for the xsim.grasp.auditor Omniverse Kit Extension.

Run through: <isaac python> tools/isaac_entry.py audit_ext
"""

from __future__ import annotations

import argparse
import sys

from ..manifest import write_json
from ..paths import REPO_ROOT, RESULTS_DIR
from ..robot import PANDA_MJCF
from .convert import PANDA_USD, convert

EXT_ROOT = REPO_ROOT / "exts" / "xsim.grasp.auditor"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Verify xsim.grasp.auditor extension against converted Panda USD")
    ap.add_argument("--out", default=str(RESULTS_DIR / "ext" / "audit_ext_verify.json"))
    args = ap.parse_args(argv)

    if str(EXT_ROOT) not in sys.path:
        sys.path.insert(0, str(EXT_ROOT))

    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    from xsim.grasp.auditor.logic import apply_stage_fixups, audit_full_stage

    from ..kinematics.mjcf import load_mjcf
    from ..perception.camera import DEFAULT_CAMERA
    from ..task import TaskSpec
    from .scene import CUBE, FLOOR, build_stage

    if not PANDA_USD.is_file():
        convert()

    stage = stage_utils.create_new_stage()
    stage_utils.add_reference_to_stage(usd_path=str(PANDA_USD), path="/World/panda", variants=[("Physics", "physx")])

    report = apply_stage_fixups(stage, "/World/panda", PANDA_MJCF)
    before_bad = report["before"]["mismatches"]
    after_bad = report["after"]["mismatches"]
    if before_bad <= 0 or after_bad != 0:
        raise RuntimeError(f"Expected before mismatches > 0 and after == 0, got {before_bad} -> {after_bad}")

    write_json(args.out, report)
    print(f"audit_ext verified: changes={report['changes_count']}, mismatches {before_bad} -> {after_bad}")

    # v2 Full Scene Audit: joints + camera near-clipping defect + collisions/materials
    spec = TaskSpec()
    model = load_mjcf(PANDA_MJCF)
    build_stage(spec, PANDA_USD, model, fixups=True, device="cpu")
    import omni.usd

    stage2 = omni.usd.get_context().get_stage()
    cam_path = "/World/OverheadCamera"
    cam_prim = UsdGeom.Camera.Define(stage2, cam_path)
    cam_prim.CreateFocalLengthAttr(DEFAULT_CAMERA.usd_focal_length_mm())
    cam_prim.CreateHorizontalApertureAttr(DEFAULT_CAMERA.horizontal_aperture_mm)
    # Intentionally start with USD default 1.0 m near clip (would clip tabletop cube at 0.77 m)
    cam_prim.CreateClippingRangeAttr(Gf.Vec2f(1.0, 1000000.0))

    v2_before = audit_full_stage(
        stage2,
        "/World/panda",
        model,
        expected_cameras={cam_path: DEFAULT_CAMERA},
        collision_roots=[FLOOR, CUBE],
        expected_friction=spec.friction,
    )
    cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 10.0))
    v2_after = audit_full_stage(
        stage2,
        "/World/panda",
        model,
        expected_cameras={cam_path: DEFAULT_CAMERA},
        collision_roots=[FLOOR, CUBE],
        expected_friction=spec.friction,
    )
    if v2_before["mismatches"] <= 0 or v2_after["mismatches"] != 0:
        raise RuntimeError(
            f"Expected v2 mismatches > 0 -> 0, got {v2_before['mismatches']} -> {v2_after['mismatches']}"
        )
    v2_out = RESULTS_DIR / "ext" / "audit_ext_v2_verify.json"
    write_json(v2_out, {"before": v2_before, "after": v2_after})
    print(
        f"audit_ext v2 verified: total={v2_after['total']} attributes, "
        f"mismatches {v2_before['mismatches']} -> {v2_after['mismatches']}"
    )
