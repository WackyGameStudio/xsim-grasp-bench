"""Seeded 7-DoF BiRRT (RRT-Connect) with shortcut smoothing and min-jerk timing (numpy only)."""

from __future__ import annotations

import numpy as np

from ..kinematics import KinematicTree
from ..kinematics.ik import IkParams, solve_ik
from ..robot import ARM_JOINTS, HOME_Q, TCP_BODY, TCP_OFFSET
from ..task import ObstacleSpec, grasp_rotation
from .collision import is_segment_valid, is_state_valid


def _nearest(nodes: list[np.ndarray], target: np.ndarray) -> int:
    arr = np.asarray(nodes)[:, :7]
    d = np.linalg.norm(arr - target[:7], axis=1)
    return int(np.argmin(d))


def _steer(q_from: np.ndarray, q_to: np.ndarray, step_size: float) -> np.ndarray:
    diff = q_to[:7] - q_from[:7]
    d = float(np.linalg.norm(diff))
    out = q_from.copy()
    if d <= step_size:
        out[:7] = q_to[:7]
    else:
        out[:7] = q_from[:7] + (step_size / d) * diff
    return out


def _extend(
    tree: KinematicTree,
    nodes: list[np.ndarray],
    parents: list[int],
    q_target: np.ndarray,
    obstacle: ObstacleSpec | None,
    carried_radius: float,
    step_size: float,
    max_tilt_rad: float | None = None,
) -> tuple[str, int]:
    idx = _nearest(nodes, q_target)
    q_near = nodes[idx]
    q_new = _steer(q_near, q_target, step_size)
    if not is_segment_valid(
        tree,
        q_near,
        q_new,
        obstacle,
        carried_radius=carried_radius,
        max_tilt_rad=max_tilt_rad,
    ):
        return "trapped", idx
    nodes.append(q_new)
    parents.append(idx)
    new_idx = len(nodes) - 1
    if float(np.linalg.norm(q_new[:7] - q_target[:7])) < 1e-4:
        return "reached", new_idx
    return "advanced", new_idx


def _connect(
    tree: KinematicTree,
    nodes: list[np.ndarray],
    parents: list[int],
    q_target: np.ndarray,
    obstacle: ObstacleSpec | None,
    carried_radius: float,
    step_size: float,
    max_tilt_rad: float | None = None,
    max_steps: int = 32,
) -> tuple[str, int]:
    status = "advanced"
    idx = len(nodes) - 1
    for _ in range(max_steps):
        status, idx = _extend(
            tree, nodes, parents, q_target, obstacle, carried_radius, step_size, max_tilt_rad=max_tilt_rad
        )
        if status != "advanced":
            break
    return status, idx


def _trace(nodes: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
    path = []
    while idx != -1:
        path.append(nodes[idx].copy())
        idx = parents[idx]
    path.reverse()
    return path


def shortcut_path(
    tree: KinematicTree,
    path: list[np.ndarray],
    obstacle: ObstacleSpec | None,
    carried_radius: float = 0.0,
    max_tilt_rad: float | None = None,
    seed: int = 0,
    iters: int = 60,
) -> list[np.ndarray]:
    if len(path) <= 2:
        return [p.copy() for p in path]
    rng = np.random.default_rng(seed)
    pts = [p.copy() for p in path]
    for _ in range(iters):
        if len(pts) <= 2:
            break
        i, j = sorted(rng.choice(len(pts), size=2, replace=False))
        if j - i <= 1:
            continue
        if is_segment_valid(
            tree,
            pts[i],
            pts[j],
            obstacle,
            carried_radius=carried_radius,
            max_tilt_rad=max_tilt_rad,
        ):
            pts = pts[: i + 1] + pts[j:]
    return pts


def _sample_upright_q(
    tree: KinematicTree,
    active: list[int],
    rng: np.random.Generator,
    q_seed: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    arch_bias: bool,
) -> np.ndarray | None:
    if arch_bias:
        p = np.array([
            0.5 * (p0[0] + p1[0]) + rng.uniform(-0.04, 0.04),
            rng.uniform(-0.05, 0.05),
            rng.uniform(0.255, 0.315),
        ])
    else:
        p = np.array([
            rng.uniform(0.38, 0.62),
            rng.uniform(-0.23, 0.22),
            rng.uniform(0.16, 0.34),
        ])
    yaw = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
    params = IkParams(max_iter=80, pos_tol=1e-4, rot_tol=1e-3)
    res = solve_ik(tree, TCP_BODY, TCP_OFFSET, p, grasp_rotation(yaw), q_seed, active, q_rest=HOME_Q, params=params)
    if not res.converged:
        return None
    out = res.q.copy()
    out[7:] = q_seed[7:]
    return out


def plan_birrt(
    tree: KinematicTree,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    obstacle: ObstacleSpec | None,
    carried_radius: float = 0.0,
    max_tilt_rad: float | None = None,
    seed: int = 0,
    max_iter: int = 800,
    step_size: float = 0.20,
) -> list[np.ndarray] | None:
    """Find a collision-free 7-DoF arm path from ``q_start`` to ``q_goal`` (fingers fixed to q_start[7:])."""
    q0 = np.asarray(q_start, dtype=float).copy()
    q1 = np.asarray(q_goal, dtype=float).copy()
    q1[7:] = q0[7:]

    if not is_state_valid(tree, q0, obstacle, carried_radius=carried_radius, max_tilt_rad=max_tilt_rad):
        return None
    if not is_state_valid(tree, q1, obstacle, carried_radius=carried_radius, max_tilt_rad=max_tilt_rad):
        return None
    if is_segment_valid(tree, q0, q1, obstacle, carried_radius=carried_radius, max_tilt_rad=max_tilt_rad):
        return [q0, q1]

    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]
    lo = tree.lower[active] + 2e-3
    hi = tree.upper[active] - 2e-3
    rng = np.random.default_rng(seed)

    p0, _ = tree.frame(tree.forward(q0), TCP_BODY, TCP_OFFSET)
    p1, _ = tree.frame(tree.forward(q1), TCP_BODY, TCP_OFFSET)

    nodes_a, parents_a = [q0], [-1]
    nodes_b, parents_b = [q1], [-1]
    swapped = False

    for it in range(max_iter):
        q_rand = None
        if max_tilt_rad is not None:
            q_seed = nodes_a[int(rng.integers(len(nodes_a)))]
            q_rand = _sample_upright_q(tree, active, rng, q_seed, p0, p1, arch_bias=(it % 3 == 0))

        if q_rand is None:
            if it % 5 == 0:
                q_rand = q0.copy()
                q_rand[:7] = 0.5 * (q0[:7] + q1[:7])
                q_rand[1] = float(np.clip(q_rand[1] - 0.55, lo[1], hi[1]))
                q_rand[3] = float(np.clip(q_rand[3] + 0.45, lo[3], hi[3]))
            else:
                q_rand = q0.copy()
                q_rand[:7] = rng.uniform(lo, hi)

        status, idx_a = _extend(
            tree, nodes_a, parents_a, q_rand, obstacle, carried_radius, step_size, max_tilt_rad=max_tilt_rad
        )
        if status != "trapped":
            c_status, idx_b = _connect(
                tree,
                nodes_b,
                parents_b,
                nodes_a[idx_a],
                obstacle,
                carried_radius,
                step_size,
                max_tilt_rad=max_tilt_rad,
            )
            if c_status == "reached":
                pa = _trace(nodes_a, parents_a, idx_a)
                pb = _trace(nodes_b, parents_b, idx_b)
                pb.reverse()
                full = pa + pb[1:]
                if swapped:
                    full.reverse()
                return shortcut_path(
                    tree,
                    full,
                    obstacle,
                    carried_radius=carried_radius,
                    max_tilt_rad=max_tilt_rad,
                    seed=seed + 1,
                )

        nodes_a, nodes_b = nodes_b, nodes_a
        parents_a, parents_b = parents_b, parents_a
        swapped = not swapped

    return None


def time_parameterize(
    path: list[np.ndarray],
    control_dt: float,
    max_joint_vel: float = 1.3,
    min_steps: int = 10,
) -> np.ndarray:
    """Resample piecewise-linear joint path with minimum-jerk arc-length timing."""
    pts = np.asarray(path, dtype=float)
    if len(pts) == 1:
        return np.repeat(pts, min_steps, axis=0)
    diffs = np.linalg.norm(np.diff(pts[:, :7], axis=0), axis=1)
    max_d = np.max(np.abs(np.diff(pts[:, :7], axis=0)), axis=1)
    seg_times = np.maximum(max_d / max_joint_vel, 0.08)
    total_time = float(np.sum(seg_times))
    n_steps = max(min_steps, int(np.ceil(total_time / control_dt)))

    cum_dist = np.concatenate([[0.0], np.cumsum(diffs)])
    total_dist = float(cum_dist[-1])
    if total_dist < 1e-9:
        return np.repeat(pts[-1:], n_steps, axis=0)

    u = np.linspace(0.0, 1.0, n_steps + 1)[1:]
    s = u**3 * (10.0 - 15.0 * u + 6.0 * u * u) * total_dist
    out = np.empty((n_steps, pts.shape[1]), dtype=float)
    for j in range(pts.shape[1]):
        out[:, j] = np.interp(s, cum_dist, pts[:, j])
    return out
