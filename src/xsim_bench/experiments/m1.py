"""M1: Multi-object Pick-and-Place with BiRRT obstacle avoidance & Open-Loop vs Closed-Loop boundary test.

Run (MuJoCo):    uv run python -m xsim_bench.experiments.m1 --backend mujoco --n 20 --seed 0 --tag v20
Run (Isaac Sim): <isaac python> tools/isaac_entry.py m1 --backend isaac --n 5 --seed 0 --tag v20 --no-boundary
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
from ..control.closed_loop import run_closed_loop_episode
from ..control.grasp import plan_grasp
from ..episode import run_episode
from ..kinematics import KinematicTree, load_mjcf
from ..manifest import build_manifest, git_state, write_json
from ..paths import RESULTS_DIR
from ..planning import PickPlacePlan, plan_pick_place
from ..robot import PANDA_MJCF, TCP_BODY, TCP_OFFSET
from ..stats import describe, wilson
from ..task import (
    PickPlaceSpec,
    TaskSpec,
    default_dims_for_shape,
    sample_pick_poses,
    sample_poses,
)

SHAPES = ("cube", "cylinder", "box")
BOUNDARY_CONDITIONS = (
    {"friction": 1.0, "mass": 0.2},
    {"friction": 0.5, "mass": 0.1},
)


def run_pick_place_episode(
    backend,
    spec: PickPlaceSpec,
    plan: PickPlacePlan,
    index: int = 0,
    record: bool = False,
    tree: KinematicTree | None = None,
) -> dict:
    if tree is None:
        tree = KinematicTree(load_mjcf(PANDA_MJCF))
    q0 = plan.q_targets[0]
    backend.reset(plan.pose, q0)
    t0 = time.perf_counter()
    qs = np.empty((plan.n_steps, 9))
    obj_pos = np.empty((plan.n_steps, 3))
    obj_quat = np.empty((plan.n_steps, 4))
    obstacle_hit = False
    unstable = False
    for k in range(plan.n_steps):
        backend.step(plan.q_targets[k])
        s = backend.state()
        qs[k], obj_pos[k], obj_quat[k] = s.q, s.cube_pos, s.cube_quat
        if getattr(backend, "obstacle_hit", lambda: False)():
            obstacle_hit = True
        diverged = getattr(backend, "diverged", lambda: False)()
        if diverged or not (np.all(np.isfinite(s.q)) and np.all(np.isfinite(s.cube_pos))):
            unstable = True
            qs[k + 1 :], obj_pos[k + 1 :], obj_quat[k + 1 :] = np.nan, np.nan, np.nan
            break
    wall = time.perf_counter() - t0
    if unstable:
        return {
            "schema": "xsim-m1/v1",
            "backend": backend.name,
            "shape": spec.object_shape,
            "used_rrt": plan.used_rrt,
            "index": index,
            "pose": [float(v) for v in plan.pose],
            "place_xy": [float(v) for v in plan.place_xy],
            "obstacle_hit": obstacle_hit,
            "held_after_transit": False,
            "held_before_open": False,
            "success": False,
            "failure": "unstable",
            "planning_s": plan.planning_s,
            "wall_s": wall,
        }

    k_transit = plan.phase_end["transit"]
    k_pre_open = plan.phase_end["place_descend"]
    tcp_transit, _ = tree.frame(tree.forward(qs[k_transit]), TCP_BODY, TCP_OFFSET)
    tcp_pre_open, _ = tree.frame(tree.forward(qs[k_pre_open]), TCP_BODY, TCP_OFFSET)

    transit_tcp_dist_m = float(np.linalg.norm(obj_pos[k_transit] - tcp_transit))
    pre_open_tcp_dist_m = float(np.linalg.norm(obj_pos[k_pre_open] - tcp_pre_open))
    transit_gap_m = float(qs[k_transit, 7] + qs[k_transit, 8])
    pre_open_gap_m = float(qs[k_pre_open, 7] + qs[k_pre_open, 8])
    min_expected_gap = 0.5 * min(spec.object_dims[:2])

    held_after_transit = (transit_tcp_dist_m < 0.030) and (transit_gap_m >= min_expected_gap)
    held_before_open = (pre_open_tcp_dist_m < 0.030) and (pre_open_gap_m >= min_expected_gap)

    final_pos = obj_pos[-1]
    place_err_m = float(np.linalg.norm(final_pos[:2] - plan.place_xy))
    upright_on_floor = abs(float(final_pos[2]) - spec.cube_half) < 0.008
    max_z = float(np.max(obj_pos[:, 2]))
    success = (
        (not obstacle_hit)
        and held_after_transit
        and held_before_open
        and upright_on_floor
        and (place_err_m <= spec.place_radius)
    )
    if obstacle_hit:
        failure = "obstacle_collision"
    elif success:
        failure = None
    elif max_z < spec.cube_half + 0.05:
        failure = "not_lifted"
    elif not (held_after_transit and held_before_open):
        failure = "dropped_in_transit"
    elif not upright_on_floor:
        failure = "tipped_over"
    else:
        failure = "place_offset"

    out = {
        "schema": "xsim-m1/v1",
        "backend": backend.name,
        "shape": spec.object_shape,
        "used_rrt": plan.used_rrt,
        "index": index,
        "pose": [float(v) for v in plan.pose],
        "place_xy": [float(v) for v in plan.place_xy],
        "obstacle_hit": bool(obstacle_hit),
        "held_after_transit": bool(held_after_transit),
        "held_before_open": bool(held_before_open),
        "pre_open_tcp_dist_mm": pre_open_tcp_dist_m * 1e3,
        "pre_open_gap_mm": pre_open_gap_m * 1e3,
        "place_err_mm": place_err_m * 1e3,
        "final_z_mm": float(final_pos[2]) * 1e3,
        "max_z_mm": max_z * 1e3,
        "success": bool(success),
        "failure": failure,
        "planning_s": plan.planning_s,
        "wall_s": wall,
    }
    if record:
        out["_trajectory"] = {"q": qs, "cube_pos": obj_pos, "cube_quat": obj_quat, "phase": plan.phase}
    return out


def _run_shape_mode(backend_name: str, tree: KinematicTree, shape: str, n: int, seed: int, use_rrt: bool) -> dict:
    spec = PickPlaceSpec(object_shape=shape, object_dims=default_dims_for_shape(shape))
    poses = sample_pick_poses(spec, n, seed)
    be = make_backend(backend_name, spec)
    episodes = []
    for i, pose in enumerate(poses):
        plan, info = plan_pick_place(tree, spec, pose, use_rrt=use_rrt, seed=seed + i)
        if plan is None:
            episodes.append(
                {
                    "schema": "xsim-m1/v1",
                    "backend": backend_name,
                    "shape": shape,
                    "used_rrt": use_rrt,
                    "index": i,
                    "pose": [float(v) for v in pose],
                    "obstacle_hit": False,
                    "success": False,
                    "failure": info.get("reason", "plan_failed"),
                }
            )
            continue
        episodes.append(run_pick_place_episode(be, spec, plan, index=i, tree=tree))
    versions, settings = be.versions(), be.settings()
    if hasattr(be, "close"):
        be.close()

    k_ok = sum(1 for e in episodes if e["success"])
    k_hit = sum(1 for e in episodes if e.get("obstacle_hit"))
    k_held_open = sum(1 for e in episodes if e.get("held_before_open"))
    return {
        "shape": shape,
        "used_rrt": use_rrt,
        "success": wilson(k_ok, len(episodes)),
        "held_before_open": wilson(k_held_open, len(episodes)),
        "obstacle_collisions": wilson(k_hit, len(episodes)),
        "pre_open_tcp_dist_mm": describe(e["pre_open_tcp_dist_mm"] for e in episodes if "pre_open_tcp_dist_mm" in e),
        "place_err_mm": describe(e["place_err_mm"] for e in episodes if "place_err_mm" in e),
        "planning_ms": describe(e["planning_s"] * 1e3 for e in episodes if "planning_s" in e),
        "failures": dict(sorted(Counter(e["failure"] for e in episodes if not e["success"]).items())),
        "episodes": episodes,
        "versions": versions,
        "settings": settings,
    }


def _run_boundary_comparison(backend_name: str, tree: KinematicTree, n: int, seed: int) -> list[dict]:
    base = TaskSpec()
    poses = sample_poses(base, n, seed)
    rows = []
    for cond in BOUNDARY_CONDITIONS:
        spec = replace(base, friction=cond["friction"], cube_mass=cond["mass"])
        be = make_backend(backend_name, spec)
        ol_eps, cl_eps = [], []
        for i, pose in enumerate(poses):
            plan, _ = plan_grasp(tree, spec, pose)
            if plan is None:
                continue
            ol_eps.append(run_episode(be, tree, spec, plan, index=i))
            cl_eps.append(run_closed_loop_episode(be, tree, spec, plan, index=i))
        if hasattr(be, "close"):
            be.close()
        rows.append(
            {
                "friction": cond["friction"],
                "mass": cond["mass"],
                "open_loop": {
                    "success": wilson(sum(1 for e in ol_eps if e["success"]), len(ol_eps)),
                    "slip_mm": describe(e.get("slip_mm") for e in ol_eps if "slip_mm" in e),
                    "rot_in_hand_deg": describe(e.get("rot_in_hand_deg") for e in ol_eps if "rot_in_hand_deg" in e),
                },
                "closed_loop": {
                    "success": wilson(sum(1 for e in cl_eps if e["success"]), len(cl_eps)),
                    "slip_mm": describe(e.get("slip_mm") for e in cl_eps if "slip_mm" in e),
                    "rot_in_hand_deg": describe(e.get("rot_in_hand_deg") for e in cl_eps if "rot_in_hand_deg" in e),
                    "max_contact_n": describe(e.get("max_contact_n") for e in cl_eps if "max_contact_n" in e),
                },
            }
        )
    return rows


def run_m1(
    backend: str,
    n: int,
    seed: int,
    tag: str,
    run_baseline: bool = True,
    run_boundary: bool = True,
    n_boundary: int = 20,
) -> dict:
    git_at_start = git_state()
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    out = RESULTS_DIR / "m1" / tag / backend
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_episodes = []
    shape_summaries = []
    versions, settings = None, None
    modes = (False, True) if run_baseline else (True,)
    for shape in SHAPES:
        for use_rrt in modes:
            res = _run_shape_mode(backend, tree, shape, n, seed, use_rrt=use_rrt)
            versions, settings = res.pop("versions"), res.pop("settings")
            all_episodes.extend(res.pop("episodes"))
            shape_summaries.append(res)
            print(
                f"  [m1 {backend}] shape={shape} rrt={use_rrt}: "
                f"ok={res['success']['k']}/{res['success']['n']}, "
                f"hits={res['obstacle_collisions']['k']}/{res['obstacle_collisions']['n']}",
                flush=True,
            )

    boundary = _run_boundary_comparison(backend, tree, n_boundary, seed + 1) if run_boundary else []
    wall_s = time.perf_counter() - t0

    with open(out / "episodes.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for e in all_episodes:
            f.write(json.dumps(e) + "\n")

    summary = {
        "schema": "xsim-m1/v1",
        "backend": backend,
        "n_per_shape": n,
        "seed": seed,
        "shapes": shape_summaries,
        "boundary_open_vs_closed": boundary,
        "wall_s": wall_s,
    }
    write_json(out / "summary.json", summary)
    manifest = build_manifest(
        "m1",
        {"backend": backend, "n_per_shape": n, "seed": seed, "run_baseline": run_baseline, "run_boundary": run_boundary},
        {"panda_mjcf": PANDA_MJCF},
        versions,
    )
    manifest["simulator_settings"] = settings
    manifest["git_at_start"] = git_at_start
    write_json(out / "manifest.json", manifest)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", required=True, choices=("mujoco", "isaac"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-boundary", action="store_true")
    ap.add_argument("--n-boundary", type=int, default=20)
    args = ap.parse_args(argv)
    run_m1(
        args.backend,
        args.n,
        args.seed,
        args.tag,
        run_baseline=not args.no_baseline,
        run_boundary=(not args.no_boundary) and (args.backend == "mujoco"),
        n_boundary=args.n_boundary,
    )


if __name__ == "__main__":
    main()
