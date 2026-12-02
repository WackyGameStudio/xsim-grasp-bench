from __future__ import annotations

from pathlib import Path
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_ROOT = REPO_ROOT / "exts" / "xsim.grasp.auditor"
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from xsim.grasp.auditor.logic import AuditReport, compare_joint_drive  # noqa: E402
from xsim_bench.isaac.fixups import DEG_PER_RAD, expected_drives  # noqa: E402
from xsim_bench.kinematics.mjcf import load_mjcf  # noqa: E402
from xsim_bench.robot import PANDA_MJCF  # noqa: E402


def test_extension_manifest_valid() -> None:
    toml_path = EXT_ROOT / "config" / "extension.toml"
    assert toml_path.is_file()
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert data["package"]["title"] == "XSim USD Physics Auditor"
    assert "omni.usd" in data["dependencies"]
    assert "omni.ui" in data["dependencies"]
    modules = [m["name"] for m in data["python"]["module"]]
    assert "xsim.grasp.auditor" in modules


def test_compare_joint_drive_detects_unfixed_rad_deg_and_missing_armature() -> None:
    model = load_mjcf(PANDA_MJCF)
    drives = expected_drives(model)
    j1 = drives["joint1"]

    # Simulate importer bug: rad/s stiffness written raw into degree-based field, missing armature
    bad_rows = compare_joint_drive(j1, {
        "stiffness": j1.stiffness,  # x57.3 too high compared to j1.usd_values()["stiffness"]
        "damping": j1.servo_damping,
        "maxForce": j1.max_force,
        "armature": None,
    })
    by_field = {r.field: r for r in bad_rows}
    assert by_field["stiffness"].status == "mismatch"
    assert abs(by_field["stiffness"].actual / by_field["stiffness"].expected - DEG_PER_RAD) < 1e-4
    assert by_field["armature"].status == "missing"

    good_rows = compare_joint_drive(j1, {
        **j1.usd_values(),
        "armature": j1.armature,
    })
    report = AuditReport(robot_root="/World/panda", mjcf_path=str(PANDA_MJCF), rows=tuple(good_rows))
    assert report.matches == 4
    assert report.mismatches == 0
