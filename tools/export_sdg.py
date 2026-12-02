"""Export xsim-sdg/v1 synthetic RGB-D + segmentation dataset from MuJoCo.

Usage:
    uv run python tools/export_sdg.py --n 20 --out results/sdg/sample_mujoco
"""

from xsim_bench.perception.sdg import main

if __name__ == "__main__":
    import sys

    if "--backend" not in sys.argv:
        sys.argv.extend(["--backend", "mujoco"])
    main()
