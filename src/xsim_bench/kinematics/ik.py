"""Damped least-squares inverse kinematics with joint limits and a rest-posture null-space bias (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..spatial import mat_to_rotvec, rotation_angle
from .tree import KinematicTree


@dataclass(frozen=True)
class IkParams:
    max_iter: int = 300
    pos_tol: float = 1e-5  # m
    rot_tol: float = 1e-4  # rad
    damping: float = 1e-2  # lambda in J^T (J J^T + lambda^2 I)^-1
    max_step: float = 0.2  # rad (or m) per iteration, infinity norm
    rot_weight: float = 0.5  # m per rad: how much orientation error counts against position error
    nullspace_gain: float = 0.1  # pull toward q_rest inside the null space
    limit_margin: float = 1e-3  # keep solutions this far inside the joint limits


@dataclass(frozen=True)
class IkResult:
    q: np.ndarray
    converged: bool
    iterations: int
    pos_err: float  # m
    rot_err: float  # rad


def solve_ik(
    tree: KinematicTree,
    body: str,
    offset,
    target_pos,
    target_rot,
    q0,
    active,
    q_rest=None,
    params: IkParams = IkParams(),
) -> IkResult:
    """Move the frame (``body`` + ``offset``) to the target pose using only the ``active`` joint indices."""
    active = np.asarray(active, dtype=int)
    q = np.asarray(q0, dtype=float).copy()
    q_rest = q.copy() if q_rest is None else np.asarray(q_rest, dtype=float)
    lo = tree.lower[active] + params.limit_margin
    hi = tree.upper[active] - params.limit_margin
    q[active] = np.clip(q[active], lo, hi)
    tp = np.asarray(target_pos, dtype=float)
    tR = np.asarray(target_rot, dtype=float)
    W = np.diag([1.0, 1.0, 1.0] + [params.rot_weight] * 3)
    lam2 = params.damping**2
    body_index = tree.model.body_index(body)

    for it in range(params.max_iter + 1):
        fk = tree.forward(q)
        p, R = tree.frame(fk, body_index, offset)
        e_pos = tp - p
        e_rot = mat_to_rotvec(tR @ R.T)
        pos_err = float(np.linalg.norm(e_pos))
        rot_err = rotation_angle(R, tR)
        if pos_err < params.pos_tol and rot_err < params.rot_tol:
            return IkResult(q=q, converged=True, iterations=it, pos_err=pos_err, rot_err=rot_err)
        if it == params.max_iter:
            break
        jp, jr = tree.point_jacobian(fk, body_index, p)
        J = W @ np.vstack([jp, jr])[:, active]
        e = W @ np.concatenate([e_pos, e_rot])
        JJt = J @ J.T + lam2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        if params.nullspace_gain > 0.0:
            # Exact projector (not the damped inverse) so the posture bias cannot disturb the task.
            N = np.eye(len(active)) - np.linalg.pinv(J, rcond=1e-6) @ J
            dq = dq + N @ (params.nullspace_gain * (q_rest[active] - q[active]))
        step = np.max(np.abs(dq))
        if step > params.max_step:
            dq *= params.max_step / step
        q[active] = np.clip(q[active] + dq, lo, hi)
    return IkResult(q=q, converged=False, iterations=params.max_iter, pos_err=pos_err, rot_err=rot_err)


def manipulability(tree: KinematicTree, q, body: str, offset, active) -> float:
    """Yoshikawa manipulability sqrt(det(J J^T)) of the 6 x len(active) Jacobian."""
    fk = tree.forward(np.asarray(q, dtype=float))
    p, _ = tree.frame(fk, body, offset)
    jp, jr = tree.point_jacobian(fk, body, p)
    J = np.vstack([jp, jr])[:, np.asarray(active, dtype=int)]
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
