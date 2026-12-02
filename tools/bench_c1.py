"""C1: Benchmark Python (NumPy) vs C++20 DLS-IK latency & throughput.

Usage:
    uv run python tools/bench_c1.py --n 1000 --cpp-json results/c1/cpp_bench.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from xsim_bench.kinematics import KinematicTree, load_mjcf
from xsim_bench.kinematics.ik import solve_ik
from xsim_bench.manifest import build_manifest, write_json
from xsim_bench.paths import RESULTS_DIR
from xsim_bench.robot import ARM_JOINTS, HOME_Q, PANDA_MJCF
from xsim_bench.task import TaskSpec, grasp_rotation, sample_poses


def bench_python(n: int = 1000, seed: int = 0) -> dict:
    spec = TaskSpec()
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]
    poses = sample_poses(spec, n, seed)

    # Warmup
    solve_ik(tree, "hand", [0.0, 0.0, 0.1034], np.array([0.5, 0.0, 0.025]), grasp_rotation(0.0), HOME_Q, active)

    lat_us = []
    converged = 0
    for x, y, yaw in poses:
        p = np.array([x, y, 0.025])
        R = grasp_rotation(float(yaw))
        t0 = time.perf_counter()
        res = solve_ik(tree, "hand", [0.0, 0.0, 0.1034], p, R, HOME_Q, active, q_rest=HOME_Q)
        lat_us.append((time.perf_counter() - t0) * 1e6)
        if res.converged:
            converged += 1

    arr = np.sort(np.asarray(lat_us, dtype=float))
    mean_us = float(np.mean(arr))
    return {
        "impl": "python_numpy",
        "n": n,
        "converged": converged,
        "mean_us": mean_us,
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
        "max_us": float(arr[-1]),
        "throughput_hz": 1e6 / mean_us,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpp-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "c1" / "summary.json")
    args = ap.parse_args(argv)

    py_res = bench_python(args.n, args.seed)
    out_data: dict = {"schema": "xsim-c1/v1", "python": py_res}
    if args.cpp_json and args.cpp_json.is_file():
        cpp_res = json.loads(args.cpp_json.read_text(encoding="utf-8"))
        out_data["cpp"] = cpp_res
        out_data["speedup_mean"] = py_res["mean_us"] / cpp_res["mean_us"]
        out_data["speedup_p50"] = py_res["p50_us"] / cpp_res["p50_us"]

    write_json(args.out, out_data)
    manifest = build_manifest("c1", {"n": args.n, "seed": args.seed}, {"panda_mjcf": PANDA_MJCF})
    write_json(args.out.parent / "manifest.json", manifest)
    print(json.dumps(out_data, indent=2))


if __name__ == "__main__":
    main()
