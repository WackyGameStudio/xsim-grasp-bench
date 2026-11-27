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
    from xsim_bench.task import TaskSpec, wrap_grasp_yaw

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traj", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=None, help="GIF to write")
    ap.add_argument("--frames", type=Path, default=None, help="also write every composite frame as PNG to this folder")
    ap.add_argument("--lookat-mid", action="store_true",
                    help="look at the point midway between the robot base and the cube (whole arm in view, "
                         "same framing as src/xsim_bench/isaac/render.py)")
    ap.add_argument("--stride", type=int, default=3, help="control steps per frame (50 Hz control)")
    ap.add_argument("--size", type=int, nargs=2, default=(360, 270))
    ap.add_argument("--view", choices=("fixed", "grip-axis"), default="fixed",
                    help="grip-axis: look along the finger closing axis, so rotation of the object in the hand is in the image plane")
    ap.add_argument("--azimuth", type=float, default=None, help="camera azimuth in degrees (overrides --view)")
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--distance", type=float, default=0.85)
    ap.add_argument("--lookat-z", type=float, default=0.12)
    ap.add_argument("--colors", type=int, default=128, help="GIF palette size (smaller file)")
    ap.add_argument("--hold-frames", type=int, default=12, help="extra frames repeating the last frame")
    ap.add_argument("--no-text", action="store_true", help="no labels in the image (for composing with other frames)")
    args = ap.parse_args()
    if args.out is None and args.frames is None:
        ap.error("give --out and/or --frames")
    labels = args.labels or [p.parent.name for p in args.traj]
    trajs = [np.load(p) for p in args.traj]

    be = MujocoBackend(TaskSpec())
    m, d = be.m, be.d
    w, h = args.size
    # The default offscreen framebuffer is 640x480; widen it for larger frames.
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), w)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), h)
    renderer = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    x, y = trajs[0]["pose"][:2]
    azimuth = 140.0
    if args.view == "grip-axis":
        # Fingers close along the hand y axis, which is world (cos yaw, sin yaw, 0) for grasp yaw `yaw`.
        azimuth = float(np.degrees(wrap_grasp_yaw(float(trajs[0]["pose"][2]))))
    if args.azimuth is not None:
        azimuth = args.azimuth
    if args.lookat_mid:
        x, y = 0.5 * x, 0.5 * y
    cam.lookat[:] = [x, y, args.lookat_z]
    cam.distance, cam.azimuth, cam.elevation = args.distance, azimuth, args.elevation
    if args.frames is not None:
        args.frames.mkdir(parents=True, exist_ok=True)
        for old in args.frames.glob("frame_*.png"):
            old.unlink()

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
            if not args.no_text:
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
        if args.frames is not None:
            frame.save(args.frames / f"frame_{len(frames):05d}.png")
        frames.append(frame.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT))
    if args.out is None:
        print(f"{len(frames)} frames -> {args.frames}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames += [frames[-1]] * args.hold_frames  # pause on the last frame
    ms = int(round(1000 * args.stride * float(trajs[0]["control_dt"])))
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
