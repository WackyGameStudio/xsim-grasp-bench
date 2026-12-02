"""V1: Cross-simulator camera & depth-unprojection parity audit (MuJoCo vs Isaac Sim).

Run (MuJoCo):    uv run python -m xsim_bench.experiments.v1 --backend mujoco --n 20 --seed 0
Run (Isaac Sim): <isaac python> tools/isaac_entry.py v1 --backend isaac --n 20 --seed 0
Compare both:    uv run python -m xsim_bench.experiments.v1 --compare --tag <tag>
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import time

import numpy as np

from ..backends import make_backend
from ..manifest import build_manifest, git_state, write_json
from ..paths import RESULTS_DIR
from ..perception import DEFAULT_CAMERA, estimate_object_pose
from ..robot import HOME_Q, PANDA_MJCF
from ..stats import describe
from ..task import TaskSpec, sample_poses, wrap_grasp_yaw


def _wrapped_yaw_diff_deg(a: float, b: float) -> float:
    return abs(float(np.degrees(wrap_grasp_yaw(a - b))))


def run_v1(backend: str, n: int, seed: int, tag: str) -> dict:
    git_at_start = git_state()
    spec = TaskSpec()
    cam = DEFAULT_CAMERA
    poses = sample_poses(spec, n, seed)
    be = make_backend(backend, spec)
    out = RESULTS_DIR / "v1" / tag / backend
    out.mkdir(parents=True, exist_ok=True)

    episodes = []
    t0 = time.perf_counter()
    for i, pose in enumerate(poses):
        be.reset(pose, HOME_Q)
        be.step(HOME_Q)
        s = be.state()
        frame = be.render_rgbd(cam)
        est = estimate_object_pose(frame, object_height=spec.cube_size, shape="cube")
        gt_pos = s.cube_pos
        gt_yaw = float(pose[2])
        xy_err_mm = float(np.linalg.norm(est.pos[:2] - gt_pos[:2]) * 1e3) if est.valid else float("nan")
        pos_err_mm = float(np.linalg.norm(est.pos - gt_pos) * 1e3) if est.valid else float("nan")
        z_err_mm = float(abs(est.pos[2] - gt_pos[2]) * 1e3) if est.valid else float("nan")
        yaw_err_deg = _wrapped_yaw_diff_deg(est.yaw, gt_yaw) if est.valid else float("nan")
        episodes.append(
            {
                "schema": "xsim-v1/v1",
                "backend": backend,
                "index": i,
                "gt_pose": [float(v) for v in pose],
                "gt_pos": [float(v) for v in gt_pos],
                "est_pos": [float(v) for v in est.pos],
                "est_yaw": float(est.yaw),
                "valid": bool(est.valid),
                "n_points": est.n_points,
                "n_top_points": est.n_top_points,
                "xy_err_mm": xy_err_mm,
                "z_err_mm": z_err_mm,
                "pos_err_mm": pos_err_mm,
                "yaw_err_deg": yaw_err_deg,
            }
        )
    wall_s = time.perf_counter() - t0

    with open(out / "episodes.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")

    valid_eps = [e for e in episodes if e["valid"]]
    summary = {
        "schema": "xsim-v1/v1",
        "backend": backend,
        "n": n,
        "valid_count": len(valid_eps),
        "seed": seed,
        "camera": {
            "width": cam.width,
            "height": cam.height,
            "fovy_deg": cam.fovy_deg,
            "eye": list(cam.eye),
            "lookat": list(cam.lookat),
        },
        "xy_err_mm": describe(e["xy_err_mm"] for e in valid_eps),
        "z_err_mm": describe(e["z_err_mm"] for e in valid_eps),
        "pos_err_mm": describe(e["pos_err_mm"] for e in valid_eps),
        "yaw_err_deg": describe(e["yaw_err_deg"] for e in valid_eps),
        "n_points": describe(e["n_points"] for e in valid_eps),
        "wall_s": wall_s,
    }
    write_json(out / "summary.json", summary)
    manifest = build_manifest(
        "v1",
        {"backend": backend, "n": n, "seed": seed, "task": spec.to_dict()},
        {"panda_mjcf": PANDA_MJCF},
        be.versions(),
    )
    manifest["simulator_settings"] = be.settings()
    manifest["git_at_start"] = git_at_start
    write_json(out / "manifest.json", manifest)
    if hasattr(be, "close"):
        be.close()
    return summary


def compare_v1(tag: str) -> dict:
    mj_p = RESULTS_DIR / "v1" / tag / "mujoco" / "episodes.jsonl"
    is_p = RESULTS_DIR / "v1" / tag / "isaac" / "episodes.jsonl"
    if not (mj_p.is_file() and is_p.is_file()):
        raise SystemExit(f"Need both mujoco and isaac V1 results under results/v1/{tag}/")
    mj_eps = [json.loads(line) for line in mj_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    is_eps = [json.loads(line) for line in is_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = min(len(mj_eps), len(is_eps))
    cross_xy = []
    cross_pos = []
    cross_yaw = []
    for a, b in zip(mj_eps[:n], is_eps[:n]):
        pa = np.asarray(a["est_pos"], dtype=float)
        pb = np.asarray(b["est_pos"], dtype=float)
        cross_xy.append(float(np.linalg.norm(pa[:2] - pb[:2]) * 1e3))
        cross_pos.append(float(np.linalg.norm(pa - pb) * 1e3))
        cross_yaw.append(_wrapped_yaw_diff_deg(a["est_yaw"], b["est_yaw"]))
    out = {
        "schema": "xsim-v1-compare/v1",
        "tag": tag,
        "n": n,
        "cross_sim_xy_diff_mm": describe(cross_xy),
        "cross_sim_pos_diff_mm": describe(cross_pos),
        "cross_sim_yaw_diff_deg": describe(cross_yaw),
    }
    write_json(RESULTS_DIR / "v1" / tag / "compare.json", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=("mujoco", "isaac"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args(argv)
    if args.compare:
        c = compare_v1(args.tag)
        print(
            f"V1 compare ({args.tag}, n={c['n']}): "
            f"cross pos diff p50={c['cross_sim_pos_diff_mm'].get('p50', float('nan')):.3f} mm, "
            f"yaw diff p50={c['cross_sim_yaw_diff_deg'].get('p50', float('nan')):.3f} deg"
        )
        return
    if not args.backend:
        ap.error("--backend is required unless --compare")
    s = run_v1(args.backend, args.n, args.seed, args.tag)
    print(
        f"v1 {args.backend} n={s['valid_count']}/{s['n']} -> "
        f"pos_err p50={s['pos_err_mm'].get('p50', float('nan')):.3f} mm (max {s['pos_err_mm'].get('max', float('nan')):.3f}), "
        f"yaw_err p50={s['yaw_err_deg'].get('p50', float('nan')):.3f} deg"
    )


if __name__ == "__main__":
    main()
