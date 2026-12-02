"""Synthetic Data Generation (SDG) exporter (xsim-sdg/v1) for MuJoCo and Isaac Sim."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..manifest import build_manifest, git_state, write_json
from ..paths import RESULTS_DIR
from ..robot import HOME_Q, PANDA_MJCF
from ..task import PickPlaceSpec, TaskSpec, default_dims_for_shape, sample_pick_poses, sample_poses
from .camera import DEFAULT_CAMERA, CameraSpec, project_points
from .estimator import estimate_object_pose


def _bbox_2d_from_mask(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _bbox_3d_corners(pos: np.ndarray, quat: np.ndarray, dims: tuple[float, float, float]) -> list[list[float]]:
    from ..spatial import quat_to_mat

    R = quat_to_mat(quat)
    hx, hy, hz = 0.5 * dims[0], 0.5 * dims[1], 0.5 * dims[2]
    local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=float,
    )
    world = local @ R.T + pos[None, :]
    return [[float(v) for v in row] for row in world]


def export_sdg_dataset(
    backend_name: str,
    out_dir: str | Path,
    n: int = 20,
    seed: int = 0,
    shape: str = "cube",
    cam_spec: CameraSpec = DEFAULT_CAMERA,
) -> dict:
    """Capture ``n`` RGB-D + segmentation frames and write xsim-sdg/v1 annotations."""
    from PIL import Image

    git_at_start = git_state()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("rgb", "depth", "seg"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    if shape == "cube":
        spec: TaskSpec | PickPlaceSpec = TaskSpec()
        poses = sample_poses(spec, n, seed)
        dims = (spec.cube_size, spec.cube_size, spec.cube_size)
    else:
        dims = default_dims_for_shape(shape)
        spec = PickPlaceSpec(object_shape=shape, object_dims=dims, obstacle=None)
        poses = sample_pick_poses(spec, n, seed)

    be = make_backend(backend_name, spec)
    records = []
    for i, pose in enumerate(poses):
        be.reset(pose, HOME_Q)
        be.step(HOME_Q)
        s = be.state()
        frame = be.render_rgbd(cam_spec)
        est = estimate_object_pose(frame, object_height=dims[2], shape=shape)

        rgb_rel = f"rgb/rgb_{i:04d}.png"
        depth_rel = f"depth/depth_{i:04d}.png"
        seg_rel = f"seg/seg_{i:04d}.png"

        Image.fromarray(frame.rgb).save(out / rgb_rel)
        depth_mm = np.clip(np.nan_to_num(frame.depth_m, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0.0, 65535.0)
        Image.fromarray(depth_mm.astype(np.uint16)).save(out / depth_rel)
        Image.fromarray((frame.mask.astype(np.uint8) * 255)).save(out / seg_rel)

        corners_w = np.asarray(_bbox_3d_corners(s.cube_pos, s.cube_quat, dims), dtype=float)
        uv, _ = project_points(corners_w, frame.K, frame.T_world_opt)
        records.append(
            {
                "schema": "xsim-sdg/v1",
                "index": i,
                "backend": backend_name,
                "shape": shape,
                "dims_m": list(dims),
                "rgb": rgb_rel,
                "depth_u16_mm": depth_rel,
                "seg_mask": seg_rel,
                "bbox_2d_xyxy": _bbox_2d_from_mask(frame.mask),
                "bbox_3d_world": corners_w.tolist(),
                "bbox_3d_proj_uv": uv.tolist(),
                "gt_pos": [float(v) for v in s.cube_pos],
                "gt_quat_wxyz": [float(v) for v in s.cube_quat],
                "gt_yaw_rad": float(pose[2]),
                "est_pos": [float(v) for v in est.pos] if est.valid else None,
                "est_yaw_rad": float(est.yaw) if est.valid else None,
                "K": frame.K.tolist(),
                "T_world_opt": frame.T_world_opt.tolist(),
            }
        )

    with open(out / "frames.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary = {
        "schema": "xsim-sdg/v1",
        "backend": backend_name,
        "shape": shape,
        "frames": len(records),
        "valid_masks": sum(1 for r in records if r["bbox_2d_xyxy"] is not None),
        "valid_estimates": sum(1 for r in records if r["est_pos"] is not None),
        "camera": {
            "width": cam_spec.width,
            "height": cam_spec.height,
            "fovy_deg": cam_spec.fovy_deg,
            "eye": list(cam_spec.eye),
            "lookat": list(cam_spec.lookat),
        },
    }
    write_json(out / "summary.json", summary)
    manifest = build_manifest(
        "sdg",
        {"backend": backend_name, "n": n, "seed": seed, "shape": shape},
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
    ap.add_argument("--backend", default="isaac", choices=("mujoco", "isaac"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shape", default="cube", choices=("cube", "cylinder", "box"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else RESULTS_DIR / "sdg" / f"sample_{args.backend}"
    s = export_sdg_dataset(args.backend, out, n=args.n, seed=args.seed, shape=args.shape)
    print(f"SDG ({args.backend}): {s['valid_masks']}/{s['frames']} valid frames -> {out}")


if __name__ == "__main__":
    main()
