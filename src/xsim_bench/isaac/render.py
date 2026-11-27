"""Render one X1 episode with the Isaac Sim RTX renderer while Isaac Sim (PhysX) runs it.

This is the live episode, not a replay: the backend steps PhysX exactly as in X1, and every `stride` control steps a
frame is captured with Replicator at ``delta_time=0``, which renders without advancing the timeline. The episode's
trajectory hash is compared with the recorded run (``--expect``) to show that rendering did not change the physics.

    <isaac python> tools/isaac_entry.py render --index 111 --out results/logs/render_111
    <isaac python> tools/isaac_entry.py render --index 111 --no-fixups --out results/logs/render_111_nofix \
        --expect results/x1_nofix/20261126/isaac/episodes.jsonl

The camera uses MuJoCo free-camera conventions (azimuth, elevation, distance, vertical FOV), so
`tools/render_traj.py --lookat-mid` with the same values draws the MuJoCo side from the same viewpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..control.grasp import plan_grasp
from ..episode import run_episode
from ..kinematics import KinematicTree, load_mjcf
from ..paths import REPO_ROOT
from ..robot import PANDA_MJCF
from ..task import TaskSpec, sample_poses


def mujoco_style_eye(lookat, azimuth_deg: float, elevation_deg: float, distance: float) -> np.ndarray:
    """Camera position of a MuJoCo free camera (looks along (cos el cos az, cos el sin az, sin el))."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return np.asarray(lookat, dtype=float) - distance * forward


class CapturingBackend:
    """Forwards to the Isaac backend and calls `capture` after reset and after every `stride`-th control step."""

    def __init__(self, backend, capture, stride: int):
        self.backend, self.capture, self.stride, self.k = backend, capture, stride, 0

    def reset(self, cube_pose, q0) -> None:
        self.backend.reset(cube_pose, q0)
        self.k = 0
        self.capture(0)

    def step(self, q_target) -> None:
        self.backend.step(q_target)
        self.k += 1
        if self.k % self.stride == 0:
            self.capture(self.k)

    def __getattr__(self, name):
        return getattr(self.backend, name)


def _lights(stage) -> None:
    from pxr import Gf, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/Render/Dome")
    dome.CreateIntensityAttr(700.0)
    dome.CreateColorAttr(Gf.Vec3f(0.85, 0.9, 1.0))
    sun = UsdLux.DistantLight.Define(stage, "/World/Render/Sun")
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(1.0)
    from pxr import UsdGeom

    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-50.0, 25.0, 0.0))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fixups", action="store_true")
    ap.add_argument("--out", required=True, help="folder for frame_#####.png, traj.npz and render.json")
    ap.add_argument("--expect", default="results/x1/20261126/isaac/episodes.jsonl",
                    help="episodes.jsonl of the recorded run to compare the trajectory hash with")
    ap.add_argument("--stride", type=int, default=3, help="control steps per frame (50 Hz control)")
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720))
    ap.add_argument("--azimuth", type=float, default=140.0)
    ap.add_argument("--elevation", type=float, default=-20.0)
    ap.add_argument("--distance", type=float, default=1.45)
    ap.add_argument("--lookat-z", type=float, default=0.3)
    ap.add_argument("--lookat-x", type=float, default=None, help="default: midway between robot base and cube")
    ap.add_argument("--fovy", type=float, default=45.0, help="vertical field of view (MuJoCo free camera default 45)")
    ap.add_argument("--rt-subframes", type=int, default=4)
    args = ap.parse_args(argv)

    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.png"):
        old.unlink()

    spec = TaskSpec()
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    pose = sample_poses(spec, args.n, args.seed)[args.index]
    plan, info = plan_grasp(tree, spec, pose)
    if plan is None:
        raise SystemExit(f"no plan for pose {args.index}: {info}")

    backend = make_backend("isaac", spec, fixups=not args.no_fixups)
    _lights(omni.usd.get_context().get_stage())

    w, h = args.size
    lookat = [float(pose[0]) * 0.5 if args.lookat_x is None else args.lookat_x, float(pose[1]) * 0.5, args.lookat_z]
    eye = mujoco_style_eye(lookat, args.azimuth, args.elevation, args.distance)
    aperture = 20.955
    fovx = 2.0 * math.atan(math.tan(math.radians(args.fovy) / 2.0) * w / h)
    focal = aperture / 2.0 / math.tan(fovx / 2.0)
    camera = rep.create.camera(position=tuple(eye), look_at=tuple(lookat), focal_length=focal, horizontal_aperture=aperture)
    product = rep.create.render_product(camera, (w, h))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])

    frames: list[int] = []

    def capture(k: int) -> None:
        # delta_time=0: render the current state without advancing the timeline (no physics step).
        rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0.0, pause_timeline=False)
        data = np.asarray(rgb.get_data())
        Image.fromarray(data[..., :3].astype(np.uint8)).save(out / f"frame_{len(frames):05d}.png")
        frames.append(k)

    t0 = time.perf_counter()
    result = run_episode(CapturingBackend(backend, capture, args.stride), tree, spec, plan, index=args.index, record=True)
    wall = time.perf_counter() - t0
    traj = result.pop("_trajectory")
    np.savez_compressed(out / f"traj_{args.index:03d}.npz", **traj, pose=np.array(result["pose"]), control_dt=spec.control_dt,
                        success=result["success"], failure=str(result["failure"]))

    expected = None
    expect_path = Path(args.expect)
    if not expect_path.is_absolute():
        expect_path = REPO_ROOT / expect_path
    if expect_path.is_file():
        for line in expect_path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("index") == args.index:
                expected = e.get("traj_sha256")
                break
    report = {
        "index": args.index, "fixups": not args.no_fixups, "success": result["success"], "failure": result["failure"],
        "traj_sha256": result["traj_sha256"], "expected_traj_sha256": expected, "expected_from": str(args.expect),
        "same_trajectory_as_recorded_run": expected == result["traj_sha256"] if expected else None,
        "frames": len(frames), "control_steps_per_frame": args.stride, "size": [w, h],
        "camera": {"eye": [float(v) for v in eye], "lookat": lookat, "fovy_deg": args.fovy},
        "renderer": "Isaac Sim RTX (Replicator rgb annotator, delta_time=0)", "rt_subframes": args.rt_subframes,
        "wall_s": round(wall, 1),
    }
    (out / "render.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1), flush=True)
    backend.close()
