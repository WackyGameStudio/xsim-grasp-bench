"""Run one pick episode on any backend and score it with simulator-independent metrics."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from .control.grasp import PHASES, GraspPlan
from .kinematics import KinematicTree
from .robot import TCP_BODY, TCP_OFFSET
from .spatial import quat_to_mat, rotation_angle
from .task import TaskSpec

SCHEMA = "xsim-episode/v1"
UNSTABLE_SPEED = 5.0  # m/s, cube speed treated as a blow-up
LIFTED_AT_SOME_POINT = 0.05  # m above start: the cube was in the hand at some point


def _tcp(tree: KinematicTree, q):
    return tree.frame(tree.forward(q), TCP_BODY, TCP_OFFSET)


def run_episode(backend, tree: KinematicTree, spec: TaskSpec, plan: GraspPlan, index: int = 0,
                record: bool = False) -> dict:
    q0 = plan.q_targets[0]
    backend.reset(plan.pose, q0)
    s0 = backend.state()  # state as set by reset, before any physics step
    init_h = hashlib.sha256(b"".join(np.ascontiguousarray(a, dtype=float).tobytes()
                                      for a in (s0.q, s0.cube_pos, s0.cube_quat))).hexdigest()
    n = plan.n_steps
    qs = np.empty((n, 9))
    cube = np.empty((n, 3))
    cube_quat = np.empty((n, 4))
    t0 = time.perf_counter()
    unstable = False
    for k in range(n):
        backend.step(plan.q_targets[k])
        s = backend.state()
        qs[k], cube[k], cube_quat[k] = s.q, s.cube_pos, s.cube_quat
        diverged = getattr(backend, "diverged", lambda: False)()
        if diverged or not (np.all(np.isfinite(s.q)) and np.all(np.isfinite(s.cube_pos))):
            unstable = True
            qs[k + 1:], cube[k + 1:], cube_quat[k + 1:] = np.nan, np.nan, np.nan
            break
    wall = time.perf_counter() - t0

    e = plan.phase_end
    result = {
        "schema": SCHEMA,
        "backend": backend.name,
        "index": index,
        "pose": [float(v) for v in plan.pose],
        "grasp_yaw": plan.grasp_yaw,
        "wall_s": wall,
        "control_steps": n,
    }
    if unstable:
        result.update({"success": False, "failure": "unstable"})
        return result

    speed = np.linalg.norm(np.diff(cube, axis=0), axis=1) / plan.control_dt
    if np.max(speed) > UNSTABLE_SPEED:
        unstable = True

    z0 = cube[e["settle"], 2]
    xy0 = cube[e["settle"], :2]
    ee_err = {}
    for name in ("pregrasp", "descend", "lift"):
        p, _ = _tcp(tree, qs[e[name]])
        ee_err[name] = float(np.linalg.norm(p - plan.tcp_targets[e[name]]) * 1e3)
    p_close, R_close = _tcp(tree, qs[e["close"]])
    p_end, R_end = _tcp(tree, qs[e["hold"]])
    rel_close = R_close.T @ (cube[e["close"]] - p_close)
    rel_end = R_end.T @ (cube[e["hold"]] - p_end)
    # Rotation of the cube relative to the hand between the end of closing and the end of holding.
    rot_in_hand = rotation_angle(R_close.T @ quat_to_mat(cube_quat[e["close"]]),
                                 R_end.T @ quat_to_mat(cube_quat[e["hold"]]))
    lift = float(cube[e["hold"], 2] - z0)
    max_lift = float(np.max(cube[e["close"]:, 2]) - z0)
    centred = float(np.linalg.norm(cube[e["hold"]] - p_end))
    finger_gap_end = float(qs[e["hold"], 7] + qs[e["hold"], 8])

    success = (not unstable) and lift >= spec.success_height and centred < spec.success_radius
    if unstable:
        failure = "unstable"
    elif success:
        failure = None
    elif max_lift >= LIFTED_AT_SOME_POINT:
        # Lifted at some point: either it fell out, or it is still held but slid too far along the pads.
        failure = "dropped" if lift < spec.success_height else "slipped"
    else:
        failure = "not_lifted"

    h = hashlib.sha256()
    h.update(qs.tobytes())
    h.update(cube.tobytes())
    result.update({
        "success": bool(success),
        "failure": failure,
        "cube_z0_mm": float(z0 * 1e3),
        "ee_err_mm": ee_err,
        "push_mm": float(np.linalg.norm(cube[e["descend"], :2] - xy0) * 1e3),
        "slip_mm": float(np.linalg.norm(rel_end - rel_close) * 1e3),
        "rot_in_hand_deg": float(np.degrees(rot_in_hand)),
        # Secondary outcome: the cube is up at the end, however it sits in the hand.
        "held": bool((not unstable) and lift >= spec.success_height),
        "lift_mm": lift * 1e3,
        "max_lift_mm": max_lift * 1e3,
        "centre_err_mm": centred * 1e3,
        "finger_gap_end_mm": finger_gap_end * 1e3,
        "max_cube_speed": float(np.max(speed)),
        "traj_sha256": h.hexdigest(),
        # Hash of the commanded targets alone: separates planner (NumPy/BLAS) differences from simulator ones.
        "plan_sha256": hashlib.sha256(np.ascontiguousarray(plan.q_targets).tobytes()).hexdigest(),
        "init_sha256": init_h,
    })
    if record:
        result["_trajectory"] = {"q": qs, "cube_pos": cube, "cube_quat": cube_quat, "phase": plan.phase}
    return result


__all__ = ["PHASES", "SCHEMA", "run_episode"]
