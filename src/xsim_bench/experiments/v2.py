"""V2: Vision-in-the-Loop grasping (no oracle pose) and depth-noise / Hand-Eye calibration sensitivity.

Run (MuJoCo):    uv run python -m xsim_bench.experiments.v2 --backend mujoco --n 100 --seed 0
Run (Isaac Sim): <isaac python> tools/isaac_entry.py v2 --backend isaac --n 20 --seed 0 --no-sweep
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import datetime as _dt
import json
import time

import numpy as np

from ..backends import make_backend
from ..control.grasp import plan_grasp
from ..episode import run_episode
from ..kinematics import KinematicTree, load_mjcf
from ..manifest import build_manifest, git_state, write_json
from ..paths import RESULTS_DIR
from ..perception import DEFAULT_CAMERA, DepthNoiseConfig, apply_depth_noise, estimate_object_pose
from ..robot import HOME_Q, PANDA_MJCF
from ..stats import describe, wilson
from ..task import TaskSpec, sample_poses

SIGMA_MM_GRID = (0.0, 1.0, 2.0, 5.0)
BIAS_MM_GRID = (0.0, 2.0, 5.0, 10.0, 15.0)


def _run_vision_batch(
    be,
    tree: KinematicTree,
    spec: TaskSpec,
    poses: np.ndarray,
    noise_cfg: DepthNoiseConfig,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    episodes = []
    for i, gt_pose in enumerate(poses):
        be.reset(gt_pose, HOME_Q)
        be.step(HOME_Q)
        raw_frame = be.render_rgbd(DEFAULT_CAMERA)
        noisy_frame = apply_depth_noise(raw_frame, noise_cfg, rng)
        est = estimate_object_pose(noisy_frame, object_height=spec.cube_size, shape="cube")
        if not est.valid:
            episodes.append(
                {
                    "schema": "xsim-v2/v1",
                    "backend": be.name,
                    "index": i,
                    "pose": [float(v) for v in gt_pose],
                    "success": False,
                    "failure": "perception_invalid",
                    "est_valid": False,
                }
            )
            continue

        est_pose = (float(est.pos[0]), float(est.pos[1]), float(est.yaw))
        plan, info = plan_grasp(tree, spec, est_pose)
        if plan is None:
            episodes.append(
                {
                    "schema": "xsim-v2/v1",
                    "backend": be.name,
                    "index": i,
                    "pose": [float(v) for v in gt_pose],
                    "est_pose": list(est_pose),
                    "success": False,
                    "failure": "ik",
                    "plan": info,
                }
            )
            continue

        # Plan used ONLY estimated pose; simulation runs on true ground-truth floor pose.
        ep = run_episode(be, tree, spec, replace(plan, pose=np.asarray(gt_pose, dtype=float)), index=i)
        ep["est_pose"] = list(est_pose)
        ep["vision_xy_err_mm"] = float(np.linalg.norm(est.pos[:2] - gt_pose[:2]) * 1e3)
        episodes.append(ep)
    return episodes


def run_v2(
    backend: str,
    n: int,
    seed: int,
    tag: str,
    run_sweep: bool = True,
    n_sweep: int = 25,
) -> dict:
    git_at_start = git_state()
    spec = TaskSpec()
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    be = make_backend(backend, spec)
    out = RESULTS_DIR / "v2" / tag / backend
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    poses = sample_poses(spec, n, seed)
    clean_eps = _run_vision_batch(be, tree, spec, poses, DepthNoiseConfig(), seed=seed + 100)
    with open(out / "episodes.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for e in clean_eps:
            f.write(json.dumps(e) + "\n")

    clean_k = sum(1 for e in clean_eps if e["success"])
    clean_fails = dict(sorted(Counter(e["failure"] for e in clean_eps if not e["success"]).items()))

    sweep_cells = []
    if run_sweep:
        sweep_poses = sample_poses(spec, n_sweep, seed + 1)
        for sigma_mm in SIGMA_MM_GRID:
            for bias_mm in BIAS_MM_GRID:
                cfg = DepthNoiseConfig(
                    sigma_depth_m=sigma_mm * 1e-3,
                    dropout_prob=0.02 if sigma_mm > 0.0 else 0.0,
                    extrinsic_xy_bias_m=(bias_mm * 1e-3, 0.0),
                )
                eps = _run_vision_batch(be, tree, spec, sweep_poses, cfg, seed=seed + int(sigma_mm * 100 + bias_mm))
                k = sum(1 for e in eps if e["success"])
                sweep_cells.append(
                    {
                        "sigma_depth_mm": sigma_mm,
                        "cal_bias_mm": bias_mm,
                        "success": wilson(k, len(eps)),
                        "vision_xy_err_mm": describe(e.get("vision_xy_err_mm") for e in eps if "vision_xy_err_mm" in e),
                        "failures": dict(sorted(Counter(e["failure"] for e in eps if not e["success"]).items())),
                    }
                )
                print(
                    f"  [v2 {backend}] sigma={sigma_mm:.0f}mm bias={bias_mm:.0f}mm -> {k}/{len(eps)}",
                    flush=True,
                )

    wall_s = time.perf_counter() - t0
    summary = {
        "schema": "xsim-v2/v1",
        "backend": backend,
        "n": n,
        "seed": seed,
        "clean_vision": {
            "success": wilson(clean_k, n),
            "failures": clean_fails,
            "vision_xy_err_mm": describe(e.get("vision_xy_err_mm") for e in clean_eps if "vision_xy_err_mm" in e),
            "slip_mm": describe(e.get("slip_mm") for e in clean_eps if "slip_mm" in e),
            "centre_err_mm": describe(e.get("centre_err_mm") for e in clean_eps if "centre_err_mm" in e),
        },
        "sweep": {
            "n_per_cell": n_sweep if run_sweep else 0,
            "sigma_mm_grid": list(SIGMA_MM_GRID),
            "bias_mm_grid": list(BIAS_MM_GRID),
            "cells": sweep_cells,
        },
        "wall_s": wall_s,
    }
    write_json(out / "summary.json", summary)
    manifest = build_manifest(
        "v2",
        {"backend": backend, "n": n, "seed": seed, "run_sweep": run_sweep, "n_sweep": n_sweep, "task": spec.to_dict()},
        {"panda_mjcf": PANDA_MJCF},
        be.versions(),
    )
    manifest["simulator_settings"] = be.settings()
    manifest["git_at_start"] = git_at_start
    write_json(out / "manifest.json", manifest)
    if hasattr(be, "close"):
        be.close()
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", required=True, choices=("mujoco", "isaac"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-sweep", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--no-sweep", action="store_true")
    args = ap.parse_args(argv)
    s = run_v2(
        args.backend,
        args.n,
        args.seed,
        args.tag,
        run_sweep=(not args.no_sweep) and (args.backend == "mujoco"),
        n_sweep=args.n_sweep,
    )
    c = s["clean_vision"]["success"]
    print(
        f"v2 {args.backend} clean vision: {c['k']}/{c['n']} = {c['p']:.3f} "
        f"(95% CI {c['lo']:.3f}-{c['hi']:.3f}), "
        f"vision_xy_err p50={s['clean_vision']['vision_xy_err_mm'].get('p50', float('nan')):.2f} mm"
    )


if __name__ == "__main__":
    main()
