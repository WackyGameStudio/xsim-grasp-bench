"""X1: the same N cube poses, the same open-loop pick plan, one simulator per run.

Run (MuJoCo):    uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 200 --seed 0
Run (Isaac Sim): <isaac python> tools/isaac_entry.py x1 --backend isaac --n 200 --seed 0
R1 (determinism) = the same command with --repeat 3: every repeat must give the same run digest.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import time
from collections import Counter

import numpy as np

from ..backends import make_backend
from ..control.grasp import plan_grasp
from ..episode import run_episode
from ..kinematics import KinematicTree, load_mjcf
from ..manifest import build_manifest, git_state, write_json
from ..paths import RESULTS_DIR
from ..robot import PANDA_MJCF
from ..stats import describe, wilson
from ..task import TaskSpec, sample_poses

METRICS = ("push_mm", "slip_mm", "rot_in_hand_deg", "lift_mm", "centre_err_mm", "cube_z0_mm", "finger_gap_end_mm")


def summarize(episodes: list[dict]) -> dict:
    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    fails = Counter(e["failure"] for e in episodes if not e["success"])
    ok = [e for e in episodes if "ee_err_mm" in e]
    return {
        "success": wilson(k, n),
        "held": wilson(sum(bool(e.get("held")) for e in episodes), n),
        "failures": dict(sorted(fails.items())),
        "metrics": {m: describe(e.get(m) for e in ok) for m in METRICS},
        "ee_err_mm": {ph: describe(e["ee_err_mm"][ph] for e in ok) for ph in ("pregrasp", "descend", "lift")},
    }


def run_digest(episodes: list[dict]) -> str:
    h = hashlib.sha256()
    for e in episodes:
        h.update(e.get("traj_sha256", e.get("failure", "none")).encode())
    return h.hexdigest()


def run_backend(backend: str, n: int, seed: int, spec: TaskSpec, backend_kwargs: dict | None = None,
                progress: bool = True, only: set[int] | None = None, record: bool = False):
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    poses = sample_poses(spec, n, seed)
    t_build = time.perf_counter()
    be = make_backend(backend, spec, **(backend_kwargs or {}))
    t_build = time.perf_counter() - t_build
    episodes = []
    t0 = time.perf_counter()
    for i, pose in enumerate(poses):
        if only is not None and i not in only:
            continue
        plan, info = plan_grasp(tree, spec, pose)
        if plan is None:
            episodes.append({"schema": "xsim-episode/v1", "backend": backend, "index": i,
                             "pose": [float(v) for v in pose], "success": False, "failure": "ik", "plan": info})
            continue
        episodes.append(run_episode(be, tree, spec, plan, index=i, record=record))
        if progress and (i + 1) % 25 == 0:
            done = sum(e["success"] for e in episodes)
            print(f"  [{backend}] {i + 1}/{n} success {done}  {time.perf_counter() - t0:.1f}s", flush=True)
    total = time.perf_counter() - t0
    sim = sum(e.get("wall_s", 0.0) for e in episodes)  # simulator stepping + state reads only
    steps = sum(e.get("control_steps", 0) for e in episodes) * int(round(spec.control_dt / spec.physics_dt))
    timing = {"backend_build_s": t_build, "total_s": total, "planning_s": total - sim, "simulation_s": sim,
              "physics_steps": steps, "physics_steps_per_s": steps / sim if sim > 0 else None}
    return be, episodes, timing


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", required=True, choices=("mujoco", "isaac"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1, help="R1: run the same episodes this many times")
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--exp", default=None, help="results folder name (default x1, or r1 with --repeat > 1)")
    ap.add_argument("--no-fixups", action="store_true", help="isaac only: use the importer output as is (ablation)")
    ap.add_argument("--only", default=None, help="comma-separated episode indices to run (poses still from --seed)")
    ap.add_argument("--record", action="store_true", help="save per-episode trajectories (traj_<index>.npz)")
    args = ap.parse_args(argv)
    if args.no_fixups and args.backend != "isaac":
        ap.error("--no-fixups applies to the isaac backend only")

    git_at_start = git_state()
    spec = TaskSpec()
    only = {int(i) for i in args.only.split(",")} if args.only else None
    exp = args.exp or ("traj" if only is not None else "r1" if args.repeat > 1 else "x1")
    out = RESULTS_DIR / exp / args.tag / args.backend
    kwargs = {"fixups": False} if args.no_fixups else {}
    digests, timings = [], []
    be = episodes = None
    for r in range(args.repeat):
        be, episodes, timing = run_backend(args.backend, args.n, args.seed, spec, kwargs, only=only,
                                           record=args.record)
        digests.append(run_digest(episodes))
        timings.append(timing)
        if hasattr(be, "close") and r < args.repeat - 1:
            be.close()

    out.mkdir(parents=True, exist_ok=True)
    for e in episodes:
        traj = e.pop("_trajectory", None)
        if traj is not None:
            np.savez_compressed(out / f"traj_{e['index']:03d}.npz", **traj, pose=np.array(e["pose"]),
                                control_dt=spec.control_dt, success=e["success"], failure=str(e["failure"]))
    with open(out / "episodes.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    summary = {
        "schema": "xsim-x1/v1",
        "backend": args.backend,
        "n": args.n,
        "seed": args.seed,
        "task_digest": spec.digest(),
        "poses_sha256": hashlib.sha256(sample_poses(spec, args.n, args.seed).tobytes()).hexdigest(),
        **summarize(episodes),
        "run_digest": digests[-1],
    }
    if args.repeat > 1:
        summary["r1"] = {"repeats": args.repeat, "identical": len(set(digests)) == 1, "digests": digests}
    write_json(out / "summary.json", summary)
    manifest = build_manifest(exp, {"backend": args.backend, "n": args.n, "seed": args.seed, "repeat": args.repeat,
                                    "backend_kwargs": kwargs, "task": spec.to_dict()},
                              {"panda_mjcf": PANDA_MJCF}, be.versions())
    manifest["simulator_settings"] = be.settings()
    manifest["git_at_start"] = git_at_start
    manifest["timing"] = timings
    write_json(out / "manifest.json", manifest)
    if hasattr(be, "close"):
        be.close()

    s = summary["success"]
    print(f"{exp} {args.backend} n={args.n} seed={args.seed} -> {out}")
    print(f"success {s['k']}/{s['n']} = {s['p']:.3f} (95% CI {s['lo']:.3f}-{s['hi']:.3f}), failures {summary['failures']}")
    print(f"slip p50 {summary['metrics']['slip_mm'].get('p50', float('nan')):.2f} mm, "
          f"ee_err lift p50 {summary['ee_err_mm']['lift'].get('p50', float('nan')):.2f} mm, "
          f"{np.mean([t['physics_steps_per_s'] for t in timings]):.0f} physics steps/s")
    print(f"run digest {summary['run_digest']}")
    if args.repeat > 1:
        print(f"R1 identical over {args.repeat} repeats: {summary['r1']['identical']}")
        if not summary["r1"]["identical"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
