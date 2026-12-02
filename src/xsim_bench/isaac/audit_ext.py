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
    from xsim.grasp.auditor.logic import apply_stage_fixups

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
