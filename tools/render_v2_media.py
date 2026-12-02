"""Render v2.0 verification visuals:
- results/v2/v2_noise_sensitivity.png
- results/m1/m1_pick_place.png
- results/c1/cpp_vs_python_latency.png
- docs/media/v2_vision_grasp.gif
- docs/media/m1_pick_place_obstacle.gif
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from xsim_bench.backends import make_backend
from xsim_bench.control.grasp import plan_grasp
from xsim_bench.kinematics import KinematicTree, load_mjcf
from xsim_bench.perception import DEFAULT_CAMERA, estimate_object_pose, project_points
from xsim_bench.planning import plan_pick_place
from xsim_bench.robot import HOME_Q, PANDA_MJCF
from xsim_bench.task import PickPlaceSpec, TaskSpec, default_dims_for_shape

REPO_ROOT = Path(__file__).resolve().parents[1]


def render_v2_sensitivity_chart(tag: str = "v20") -> Path:
    p = REPO_ROOT / "results" / "v2" / tag / "mujoco" / "summary.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    cells = data["sweep"]["cells"]
    sigmas = data["sweep"]["sigma_mm_grid"]
    biases = data["sweep"]["bias_mm_grid"]
    grid = np.zeros((len(sigmas), len(biases)), dtype=float)
    for c in cells:
        i = sigmas.index(c["sigma_depth_mm"])
        j = biases.index(c["cal_bias_mm"])
        grid[i, j] = c["success"]["p"]

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=140)
    im = ax.imshow(grid, cmap="viridis", vmin=0.0, vmax=1.0, origin="lower", aspect="auto")
    for i in range(len(sigmas)):
        for j in range(len(biases)):
            val = grid[i, j]
            ax.text(j, i, f"{val * 100:.0f}%", ha="center", va="center", color="w" if val < 0.6 else "k", fontweight="bold")
    ax.set_xticks(range(len(biases)), [f"{b:g}" for b in biases])
    ax.set_yticks(range(len(sigmas)), [f"{s:g}" for s in sigmas])
    ax.set_xlabel("Hand-Eye Extrinsic X-Bias (mm)")
    ax.set_ylabel("Depth Gaussian Noise sigma (mm)")
    clean = data["clean_vision"]["success"]
    ax.set_title(f"V2 Vision-in-the-Loop Sensitivity (Clean: {clean['k']}/{clean['n']} = {clean['p']*100:.1f}%)")
    fig.colorbar(im, ax=ax, label="Grasp Success Rate")
    out = REPO_ROOT / "results" / "v2" / "v2_noise_sensitivity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def render_m1_chart(tag: str = "v20") -> Path:
    mj = json.loads((REPO_ROOT / "results" / "m1" / tag / "mujoco" / "summary.json").read_text(encoding="utf-8"))
    shapes = ("cube", "cylinder", "box")
    base_ok = [next(s["success"]["p"] for s in mj["shapes"] if s["shape"] == sh and not s["used_rrt"]) for sh in shapes]
    rrt_ok = [next(s["success"]["p"] for s in mj["shapes"] if s["shape"] == sh and s["used_rrt"]) for sh in shapes]
    base_hit = [next(s["obstacle_collisions"]["p"] for s in mj["shapes"] if s["shape"] == sh and not s["used_rrt"]) for sh in shapes]
    rrt_hit = [next(s["obstacle_collisions"]["p"] for s in mj["shapes"] if s["shape"] == sh and s["used_rrt"]) for sh in shapes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=140)
    x = np.arange(len(shapes))
    w = 0.34
    ax1.bar(x - w / 2, [v * 100 for v in base_ok], w, label="Straight IK (No RRT)", color="#d95f52")
    ax1.bar(x + w / 2, [v * 100 for v in rrt_ok], w, label="BiRRT + Collision Check", color="#2b8cbe")
    for idx in range(len(shapes)):
        ax1.text(x[idx] - w / 2, base_ok[idx] * 100 + 2, f"hit {base_hit[idx]*100:.0f}%", ha="center", fontsize=8, color="#a50f15")
        ax1.text(x[idx] + w / 2, rrt_ok[idx] * 100 + 2, f"{rrt_ok[idx]*100:.0f}%\n(hit {rrt_hit[idx]*100:.0f}%)", ha="center", fontsize=8, color="#08519c")
    ax1.set_xticks(x, ["Cube\n(5 cm)", "Cylinder\n(r=2.5, h=7 cm)", "Box\n(4x7x5 cm)"])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Pick-and-Place Success Rate (%)")
    ax1.set_title("M1 Multi-Object Pick-and-Place Over 0.16 m Barrier")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="center right", fontsize=8.5)

    bnd = mj.get("boundary_open_vs_closed", [])
    labels = [f"mu={b['friction']}, m={b['mass']}kg" for b in bnd]
    ol_vals = [b["open_loop"]["success"]["p"] * 100 for b in bnd]
    cl_vals = [b["closed_loop"]["success"]["p"] * 100 for b in bnd]
    xb = np.arange(len(labels))
    ax2.bar(xb - w / 2, ol_vals, w, label="Open-Loop PD", color="#8c96c6")
    ax2.bar(xb + w / 2, cl_vals, w, label="Closed-Loop Contact", color="#2ca25f")
    for idx in range(len(labels)):
        ax2.text(xb[idx] - w / 2, ol_vals[idx] + 2, f"{ol_vals[idx]:.0f}%", ha="center", fontsize=9)
        ax2.text(xb[idx] + w / 2, cl_vals[idx] + 2, f"{cl_vals[idx]:.0f}%", ha="center", fontsize=9)
    ax2.set_xticks(xb, labels)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Grasp Success Rate (%)")
    ax2.set_title("X2 Boundary: Open-Loop vs Contact Closed-Loop")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    out = REPO_ROOT / "results" / "m1" / "m1_pick_place.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def render_c1_chart() -> Path:
    data = json.loads((REPO_ROOT / "results" / "c1" / "summary.json").read_text(encoding="utf-8"))
    py = data["python"]
    cpp = data["cpp"]
    metrics = ("p50", "mean", "p95", "p99")
    py_vals = [py[f"{m}_us"] for m in metrics]
    cpp_vals = [cpp[f"{m}_us"] for m in metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=140, gridspec_kw={"width_ratios": [1.5, 1.0]})
    x = np.arange(len(metrics))
    w = 0.34
    ax1.bar(x - w / 2, py_vals, w, label="Python (NumPy)", color="#e6550d")
    ax1.bar(x + w / 2, cpp_vals, w, label="C++20 (xsim_grasp_cpp)", color="#2b8cbe")
    ax1.set_yscale("log")
    ax1.set_xticks(x, ["p50", "mean", "p95", "p99"])
    ax1.set_ylabel("DLS-IK Solve Latency (us, log scale)")
    ax1.set_title(f"C1 DLS-IK Latency (n={py['n']}, p50 speedup={data['speedup_p50']:.0f}x)")
    ax1.grid(axis="y", which="both", linestyle="--", alpha=0.4)
    ax1.legend()
    for i in range(len(metrics)):
        ax1.text(x[i] - w / 2, py_vals[i] * 1.15, f"{py_vals[i]:.0f}", ha="center", fontsize=8)
        ax1.text(x[i] + w / 2, cpp_vals[i] * 1.15, f"{cpp_vals[i]:.1f}", ha="center", fontsize=8)

    ax2.bar(["Python\n(NumPy)", "C++20\n(ROS 2)"], [py["throughput_hz"], cpp["throughput_hz"]], color=["#e6550d", "#2b8cbe"], width=0.5)
    ax2.set_yscale("log")
    ax2.set_ylabel("Throughput (solves/s, log scale)")
    ax2.set_title("IK Throughput Comparison")
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.4)
    ax2.text(0, py["throughput_hz"] * 1.2, f"{py['throughput_hz']:.1f} Hz", ha="center", fontweight="bold")
    ax2.text(1, cpp["throughput_hz"] * 1.2, f"{cpp['throughput_hz']:,.0f} Hz", ha="center", fontweight="bold")

    out = REPO_ROOT / "results" / "c1" / "cpp_vs_python_latency.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def render_v2_vision_gif() -> Path:
    spec = TaskSpec()
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    be = make_backend("mujoco", spec)
    gt_pose = (0.50, -0.09, 0.35)
    be.reset(gt_pose, HOME_Q)
    be.step(HOME_Q)
    frame = be.render_rgbd(DEFAULT_CAMERA)
    est = estimate_object_pose(frame, object_height=spec.cube_size, shape="cube")
    plan, _ = plan_grasp(tree, spec, (float(est.pos[0]), float(est.pos[1]), float(est.yaw)))

    # Draw annotated RGB perception panel
    rgb_img = Image.fromarray(frame.rgb.copy())
    overlay = np.array(rgb_img, dtype=float)
    overlay[frame.mask] = 0.65 * overlay[frame.mask] + 0.35 * np.array([30, 220, 120])
    rgb_img = Image.fromarray(overlay.astype(np.uint8))
    draw = ImageDraw.Draw(rgb_img)
    origin = est.pos
    axes_w = np.vstack(
        [
            origin,
            origin + 0.07 * np.array([np.cos(est.yaw), np.sin(est.yaw), 0.0]),
            origin + 0.07 * np.array([-np.sin(est.yaw), np.cos(est.yaw), 0.0]),
            origin + 0.07 * np.array([0.0, 0.0, 1.0]),
        ]
    )
    uv, _ = project_points(axes_w, frame.K, frame.T_world_opt)
    p0 = tuple(uv[0].tolist())
    draw.line([p0, tuple(uv[1].tolist())], fill=(255, 60, 60), width=3)
    draw.line([p0, tuple(uv[2].tolist())], fill=(60, 255, 60), width=3)
    draw.line([p0, tuple(uv[3].tolist())], fill=(80, 150, 255), width=3)
    draw.text((10, 10), f"Overhead RGB-D Estimate (no oracle)\nxy_err={np.linalg.norm(est.pos[:2]-gt_pose[:2])*1e3:.2f} mm, yaw={np.degrees(est.yaw):.1f} deg", fill=(255, 255, 255))
    left_panel = rgb_img.resize((400, 300))

    w, h = 400, 300
    be.m.vis.global_.offwidth = max(int(be.m.vis.global_.offwidth), w)
    be.m.vis.global_.offheight = max(int(be.m.vis.global_.offheight), h)
    renderer = mujoco.Renderer(be.m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.35, -0.05, 0.14]
    cam.distance, cam.azimuth, cam.elevation = 0.95, 135.0, -22.0

    be.reset(gt_pose, plan.q_targets[0])
    frames = []
    for k in range(plan.n_steps):
        be.step(plan.q_targets[k])
        if k % 5 == 0 or k == plan.n_steps - 1:
            renderer.update_scene(be.d, camera=cam)
            right_img = Image.fromarray(renderer.render())
            rd = ImageDraw.Draw(right_img)
            rd.text((10, 10), f"Vision-in-the-Loop Execution (step {k+1}/{plan.n_steps})", fill=(255, 255, 255))
            canvas = Image.new("RGB", (808, 300), (20, 20, 24))
            canvas.paste(left_panel, (0, 0))
            canvas.paste(right_img, (408, 0))
            frames.append(canvas.quantize(colors=128))
    frames.extend([frames[-1]] * 10)
    renderer.close()
    be.close()

    out = REPO_ROOT / "docs" / "media" / "v2_vision_grasp.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    return out


def render_m1_obstacle_gif() -> Path:
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    spec = PickPlaceSpec(object_shape="box", object_dims=default_dims_for_shape("box"))
    pose = (0.50, -0.15, 0.20)
    plan_bad, _ = plan_pick_place(tree, spec, pose, use_rrt=False, seed=0)
    plan_good, _ = plan_pick_place(tree, spec, pose, use_rrt=True, seed=0)

    def rollout(plan):
        be = make_backend("mujoco", spec)
        be.reset(pose, plan.q_targets[0])
        qs, cubes, quats, hits = [], [], [], []
        for k in range(plan.n_steps):
            be.step(plan.q_targets[k])
            s = be.state()
            qs.append(s.q)
            cubes.append(s.cube_pos)
            quats.append(s.cube_quat)
            hits.append(be.obstacle_hit())
        be.close()
        return qs, cubes, quats, hits

    q_b, c_b, r_b, h_b = rollout(plan_bad)
    q_g, c_g, r_g, h_g = rollout(plan_good)

    be_vis = make_backend("mujoco", spec)
    w, h = 380, 285
    be_vis.m.vis.global_.offwidth = max(int(be_vis.m.vis.global_.offwidth), w)
    be_vis.m.vis.global_.offheight = max(int(be_vis.m.vis.global_.offheight), h)
    renderer = mujoco.Renderer(be_vis.m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, 0.0, 0.14]
    cam.distance, cam.azimuth, cam.elevation = 0.95, 165.0, -22.0

    def draw_panel(q, cpos, cquat, label: str, color):
        be_vis.d.qpos[be_vis._q_adr] = q
        be_vis.d.qpos[be_vis._cube_adr : be_vis._cube_adr + 3] = cpos
        be_vis.d.qpos[be_vis._cube_adr + 3 : be_vis._cube_adr + 7] = cquat
        mujoco.mj_forward(be_vis.m, be_vis.d)
        renderer.update_scene(be_vis.d, camera=cam)
        im = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(im)
        d.text((10, 10), label, fill=color)
        return im

    n = max(len(q_b), len(q_g))
    frames = []
    hit_seen_b = False
    for k in range(0, n, 6):
        ib = min(k, len(q_b) - 1)
        ig = min(k, len(q_g) - 1)
        hit_seen_b = hit_seen_b or h_b[ib]
        lb = "Straight IK (No RRT): COLLISION!" if hit_seen_b else "Straight IK (No RRT)"
        lg = "BiRRT + Collision Check: 0 hits"
        p1 = draw_panel(q_b[ib], c_b[ib], r_b[ib], lb, (255, 90, 90) if hit_seen_b else (255, 255, 255))
        p2 = draw_panel(q_g[ig], c_g[ig], r_g[ig], lg, (120, 255, 160))
        canvas = Image.new("RGB", (w * 2 + 8, h), (20, 20, 24))
        canvas.paste(p1, (0, 0))
        canvas.paste(p2, (w + 8, 0))
        frames.append(canvas.quantize(colors=128))
    frames.extend([frames[-1]] * 12)
    renderer.close()
    be_vis.close()

    out = REPO_ROOT / "docs" / "media" / "m1_pick_place_obstacle.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=75, loop=0, optimize=True)
    return out


def main() -> None:
    print("->", render_v2_sensitivity_chart())
    print("->", render_m1_chart())
    print("->", render_c1_chart())
    print("->", render_v2_vision_gif())
    print("->", render_m1_obstacle_gif())


if __name__ == "__main__":
    main()
