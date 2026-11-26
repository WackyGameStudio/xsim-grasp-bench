"""K2: reachability map of the top-down pick motion (pregrasp -> grasp -> lift) with the bench IK.

Run: uv run python -m xsim_bench.experiments.k2
"""

from __future__ import annotations

import argparse
import datetime as _dt

import numpy as np

from ..kinematics import KinematicTree, load_mjcf
from ..kinematics.ik import IkParams, manipulability, solve_ik
from ..manifest import build_manifest, write_json
from ..paths import RESULTS_DIR
from ..robot import ARM_JOINTS, HOME_Q, PANDA_MJCF, TCP_BODY, TCP_OFFSET
from ..task import TaskSpec, grasp_rotation

GRID_X = np.round(np.arange(0.20, 0.8001, 0.025), 4)
GRID_Y = np.round(np.arange(-0.40, 0.4001, 0.025), 4)
GRID_YAW_DEG = (-45.0, 0.0, 45.0)


def plan_waypoints(tree: KinematicTree, spec: TaskSpec, x: float, y: float, yaw: float, params=IkParams()):
    """IK chain used by the grasp controller: home -> pregrasp -> grasp -> lift. Returns (ok, [q...], info)."""
    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]
    R = grasp_rotation(yaw)
    z0 = spec.cube_half
    targets = {
        "pregrasp": np.array([x, y, z0 + spec.pregrasp_height]),
        "grasp": np.array([x, y, z0]),
        "lift": np.array([x, y, z0 + spec.lift_height]),
    }
    q = HOME_Q.copy()
    q[7:] = spec.gripper_open
    out, iters = {}, {}
    for name, p in targets.items():
        r = solve_ik(tree, TCP_BODY, TCP_OFFSET, p, R, q, active, q_rest=HOME_Q, params=params)
        iters[name] = r.iterations
        if not r.converged:
            return False, out, {"failed_at": name, "iterations": iters}
        q = r.q
        out[name] = r.q
    return True, out, {"iterations": iters}


def joint_margin(tree: KinematicTree, q: np.ndarray, active) -> float:
    """Smallest distance to a joint limit, as a fraction of that joint's range."""
    a = np.asarray(active)
    span = tree.upper[a] - tree.lower[a]
    return float(np.min(np.minimum(q[a] - tree.lower[a], tree.upper[a] - q[a]) / span))


def run(spec: TaskSpec) -> dict:
    tree = KinematicTree(load_mjcf(PANDA_MJCF))
    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]
    shape = (len(GRID_YAW_DEG), len(GRID_X), len(GRID_Y))
    reach = np.zeros(shape, dtype=int)
    margin = np.full(shape, np.nan)
    manip = np.full(shape, np.nan)
    iters_max = 0
    for a, yaw_deg in enumerate(GRID_YAW_DEG):
        for i, x in enumerate(GRID_X):
            for j, y in enumerate(GRID_Y):
                ok, qs, info = plan_waypoints(tree, spec, x, y, np.deg2rad(yaw_deg))
                if not ok:
                    continue
                reach[a, i, j] = 1
                margin[a, i, j] = min(joint_margin(tree, q, active) for q in qs.values())
                manip[a, i, j] = manipulability(tree, qs["grasp"], TCP_BODY, TCP_OFFSET, active)
                iters_max = max(iters_max, max(info["iterations"].values()))

    in_x = (GRID_X >= spec.region_x[0] - 1e-9) & (GRID_X <= spec.region_x[1] + 1e-9)
    in_y = (GRID_Y >= spec.region_y[0] - 1e-9) & (GRID_Y <= spec.region_y[1] + 1e-9)
    region = reach[:, in_x][:, :, in_y]
    region_margin = margin[:, in_x][:, :, in_y]
    return {
        "schema": "xsim-k2/v1",
        "task": spec.to_dict(),
        "grid": {"x": GRID_X.tolist(), "y": GRID_Y.tolist(), "yaw_deg": list(GRID_YAW_DEG)},
        "reachable": reach.tolist(),
        "min_joint_margin": np.round(margin, 4).tolist(),
        "manipulability_at_grasp": np.round(manip, 5).tolist(),
        "region": {
            "cells": int(region.size),
            "reachable_fraction": float(region.mean()),
            "min_joint_margin": float(np.nanmin(region_margin)) if region.any() else None,
        },
        "whole_grid_reachable_fraction": float(reach.mean()),
        "max_iterations": int(iters_max),
    }


def plot(summary: dict, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    g = summary["grid"]
    x, y = np.array(g["x"]), np.array(g["y"])
    margin = np.array(summary["min_joint_margin"], dtype=float)
    rx, ry = summary["task"]["region_x"], summary["task"]["region_y"]
    fig, axes = plt.subplots(1, len(g["yaw_deg"]), figsize=(4.2 * len(g["yaw_deg"]), 4.2), sharey=True)
    for ax, yaw, m in zip(axes, g["yaw_deg"], margin):
        im = ax.pcolormesh(y, x, m, shading="nearest", vmin=0, vmax=0.5, cmap="viridis")
        ax.add_patch(Rectangle((ry[0], rx[0]), ry[1] - ry[0], rx[1] - rx[0], fill=False, ec="w", lw=1.5, ls="--"))
        ax.set_title(f"yaw {yaw:+.0f} deg")
        ax.set_xlabel("y (m)")
        ax.set_aspect("equal")
        ax.invert_xaxis()
    axes[0].set_ylabel("x (m)")
    fig.colorbar(im, ax=axes, label="min joint margin (fraction of range); blank = unreachable", shrink=0.85)
    fig.suptitle("K2 reachability: pregrasp -> grasp -> lift (dashed = task region)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args(argv)
    spec = TaskSpec()
    summary = run(spec)
    out = RESULTS_DIR / "k2" / args.tag
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", build_manifest("k2", {"task_digest": spec.digest()}, {"panda_mjcf": PANDA_MJCF}))
    plot(summary, out / "k2_reachability.png")
    r = summary["region"]
    print(f"K2 -> {out}")
    print(f"task region reachable {r['reachable_fraction']:.3f} of {r['cells']} cells, "
          f"min joint margin {r['min_joint_margin']}, whole grid {summary['whole_grid_reachable_fraction']:.3f}, "
          f"max IK iterations {summary['max_iterations']}")


if __name__ == "__main__":
    main()
