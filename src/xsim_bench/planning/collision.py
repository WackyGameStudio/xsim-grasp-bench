"""Conservative link-capsule vs AABB obstacle and floor collision checking (numpy only)."""

from __future__ import annotations

import numpy as np

from ..kinematics import KinematicTree
from ..robot import ARM_JOINTS, TCP_BODY, TCP_OFFSET
from ..task import ObstacleSpec

# (body_a, body_b, capsule_radius_m, floor_check)
LINK_CAPSULES: tuple[tuple[str, str, float, bool], ...] = (
    ("link0", "link1", 0.065, False),
    ("link1", "link3", 0.065, True),
    ("link3", "link4", 0.065, True),
    ("link4", "link5", 0.060, True),
    ("link5", "link7", 0.055, True),
    ("link7", "hand", 0.055, True),
    ("hand", "left_finger", 0.032, False),
    ("hand", "right_finger", 0.032, False),
)


def _sample_segments(fk, body_indices: dict[str, int], n_samples: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (P, R_radii, floor_mask) sampled along all Panda link capsules."""
    ts = np.linspace(0.0, 1.0, n_samples)[:, None]
    pts_list = []
    rad_list = []
    floor_list = []
    for ba, bb, radius, floor_check in LINK_CAPSULES:
        pa = fk.pos[body_indices[ba]]
        pb = fk.pos[body_indices[bb]]
        seg_pts = (1.0 - ts) * pa[None, :] + ts * pb[None, :]
        pts_list.append(seg_pts)
        rad_list.append(np.full(n_samples, radius, dtype=float))
        floor_list.append(np.full(n_samples, floor_check, dtype=bool))
    return np.vstack(pts_list), np.concatenate(rad_list), np.concatenate(floor_list)


def min_obstacle_clearance(
    tree: KinematicTree,
    q: np.ndarray,
    obstacle: ObstacleSpec | None,
    carried_radius: float = 0.0,
) -> float:
    """Minimum signed clearance (m) between robot capsules (+ optional carried object) and obstacle."""
    if obstacle is None:
        return float("inf")
    fk = tree.forward(q)
    bidx = {name: tree.model.body_index(name) for name in tree.model.body_names}
    pts, radii, _ = _sample_segments(fk, bidx)

    if carried_radius > 0.0:
        p_tcp, _ = tree.frame(fk, TCP_BODY, TCP_OFFSET)
        pts = np.vstack([pts, p_tcp[None, :]])
        radii = np.concatenate([radii, np.array([carried_radius])])

    c = np.asarray(obstacle.center, dtype=float)
    he = np.asarray(obstacle.half_extents, dtype=float)
    lo, hi = c - he, c + he
    clamped = np.clip(pts, lo, hi)
    dists = np.linalg.norm(pts - clamped, axis=1) - radii
    return float(np.min(dists))


def is_state_valid(
    tree: KinematicTree,
    q: np.ndarray,
    obstacle: ObstacleSpec | None,
    carried_radius: float = 0.0,
    safety_margin: float = 0.020,
    min_arm_z: float = 0.025,
    max_tilt_rad: float | None = None,
) -> bool:
    """True if joint limits, floor clearance, obstacle clearance, and optional TCP tilt are satisfied."""
    q = np.asarray(q, dtype=float)
    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]
    if np.any(q[active] < tree.lower[active] + 1e-3) or np.any(q[active] > tree.upper[active] - 1e-3):
        return False

    fk = tree.forward(q)
    if max_tilt_rad is not None:
        _, R_tcp = tree.frame(fk, TCP_BODY, TCP_OFFSET)
        # Top-down TCP has z-axis pointing down (R_tcp[2, 2] == -1.0).
        if float(R_tcp[2, 2]) > -float(np.cos(max_tilt_rad)):
            return False

    bidx = {name: tree.model.body_index(name) for name in tree.model.body_names}
    pts, radii, floor_mask = _sample_segments(fk, bidx)

    if np.any((pts[floor_mask, 2] - radii[floor_mask]) < min_arm_z):
        return False

    if obstacle is not None:
        if carried_radius > 0.0:
            p_tcp, _ = tree.frame(fk, TCP_BODY, TCP_OFFSET)
            pts = np.vstack([pts, p_tcp[None, :]])
            radii = np.concatenate([radii, np.array([carried_radius])])
        c = np.asarray(obstacle.center, dtype=float)
        he = np.asarray(obstacle.half_extents, dtype=float)
        clamped = np.clip(pts, c - he, c + he)
        dists = np.linalg.norm(pts - clamped, axis=1) - radii
        if np.any(dists < safety_margin):
            return False

    return True


def is_segment_valid(
    tree: KinematicTree,
    q0: np.ndarray,
    q1: np.ndarray,
    obstacle: ObstacleSpec | None,
    carried_radius: float = 0.0,
    step: float = 0.05,
    safety_margin: float = 0.020,
    max_tilt_rad: float | None = None,
) -> bool:
    """Check straight joint-space segment [q0, q1] at resolution ``step`` rad."""
    diff = np.asarray(q1, dtype=float) - np.asarray(q0, dtype=float)
    dist = float(np.linalg.norm(diff[:7]))
    n = max(2, int(np.ceil(dist / step)) + 1)
    for s in np.linspace(0.0, 1.0, n):
        q = q0 + s * diff
        if not is_state_valid(
            tree,
            q,
            obstacle,
            carried_radius=carried_radius,
            safety_margin=safety_margin,
            max_tilt_rad=max_tilt_rad,
        ):
            return False
    return True
