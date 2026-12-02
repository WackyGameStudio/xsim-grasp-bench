"""Run xsim_bench commands inside the Isaac Sim Python (headless).

Usage (PowerShell):
    $env:OMNI_KIT_ACCEPT_EULA = "YES"   # only after you have accepted the Isaac Sim EULA
    <isaac python> tools/isaac_entry.py convert
    <isaac python> tools/isaac_entry.py a1
    <isaac python> tools/isaac_entry.py k1 --n 1000 --seed 0
    <isaac python> tools/isaac_entry.py x1 --backend isaac --n 200 --seed 0
    <isaac python> tools/isaac_entry.py x2 --backend isaac
    <isaac python> tools/isaac_entry.py render --index 111 --out docs/media/isaac_111   (RTX frames of a live episode)

The core package is numpy-only, so it is imported from src/ without installing it into the Isaac venv.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMMANDS = ("convert", "a1", "k1", "x1", "x2", "render", "audit_ext", "v1", "v2", "m1", "sdg")


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        return 2
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y", "TRUE", "1"):
        print("Set OMNI_KIT_ACCEPT_EULA=YES for this process after accepting the Isaac Sim EULA.")
        return 2
    command, args = sys.argv[1], sys.argv[2:]
    sys.path.insert(0, str(REPO / "src"))
    # SimulationApp forwards sys.argv to Kit; keep our arguments away from it.
    sys.argv = sys.argv[:1]

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    code = 0
    try:
        if command == "convert":
            from xsim_bench.isaac.convert import main as run
        elif command == "a1":
            from xsim_bench.experiments.a1 import main as run
        elif command == "k1":
            from xsim_bench.experiments.k1 import main_isaac as run
        elif command == "x2":
            from xsim_bench.experiments.x2 import main as run
        elif command == "render":
            from xsim_bench.isaac.render import main as run
        elif command == "audit_ext":
            from xsim_bench.isaac.audit_ext import main as run
        elif command == "v1":
            from xsim_bench.experiments.v1 import main as run
        elif command == "v2":
            from xsim_bench.experiments.v2 import main as run
        elif command == "m1":
            from xsim_bench.experiments.m1 import main as run
        elif command == "sdg":
            from xsim_bench.perception.sdg import main as run
        else:
            from xsim_bench.experiments.x1 import main as run
        run(args)
    except SystemExit as e:  # argparse
        code = int(e.code or 0)
    except Exception:
        import traceback

        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    if code != 0:
        # SimulationApp.close() ends the process with status 0, which would hide the failure from callers.
        print(f"XSIM_ENTRY_FAILED code={code}", flush=True)
        os._exit(code)
    app.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
