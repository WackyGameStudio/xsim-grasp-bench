"""Render recorded trajectories side by side as a GIF, with one renderer for every simulator.

Both panels are drawn by the MuJoCo renderer from recorded joint and cube states. Only the motion comes from
each simulator, so a visual difference is a motion difference.

Usage:
    uv run python tools/render_traj.py results/traj/<tag>/mujoco/traj_007.npz results/traj/<tag>/isaac/traj_007.npz \
        --labels MuJoCo "Isaac Sim (PhysX)" --out docs/media/x1_pair_007.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PHASES = ("settle", "pregrasp", "descend", "close", "lift", "hold")


def main() -> None:
    import mujoco
    from PIL import Image, ImageDraw

    from xsim_bench.backends.mujoco_backend import MujocoBackend
    from xsim_bench.task import TaskSpec

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traj", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=3, help="control steps per frame (50 Hz control)")
    ap.add_argument("--size", type=int, nargs=2, default=(360, 270))
    args = ap.parse_args()
    labels = args.labels or [p.parent.name for p in args.traj]
    trajs = [np.load(p) for p in args.traj]

    be = MujocoBackend(TaskSpec())
    m, d = be.m, be.d
    w, h = args.size
    renderer = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    x, y = trajs[0]["pose"][:2]
    cam.lookat[:] = [x, y, 0.12]
    cam.distance, cam.azimuth, cam.elevation = 0.85, 140.0, -18.0

    n = min(len(t["q"]) for t in trajs)
    frames = []
    for k in range(0, n, args.stride):
        panels = []
        for t, label in zip(trajs, labels):
            d.qpos[be._q_adr] = t["q"][k]
            a = be._cube_adr
            d.qpos[a:a + 3] = t["cube_pos"][k]
            d.qpos[a + 3:a + 7] = t["cube_quat"][k]
            mujoco.mj_kinematics(m, d)
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            phase = PHASES[int(t["phase"][k])]
            draw.text((8, 6), label, fill=(255, 255, 255))
            draw.text((8, 20), f"t={k * float(t['control_dt']):.2f}s  {phase}", fill=(255, 255, 255))
            if k + args.stride >= n:
                outcome = "success" if bool(t["success"]) else f"fail: {t['failure']}"
                draw.text((8, h - 18), outcome, fill=(255, 255, 120))
            panels.append(img)
        frame = Image.new("RGB", (w * len(panels), h))
        for i, p in enumerate(panels):
            frame.paste(p, (i * w, 0))
        frames.append(frame.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames += [frames[-1]] * 12  # pause on the last frame
    ms = int(round(1000 * args.stride * float(trajs[0]["control_dt"])))
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
