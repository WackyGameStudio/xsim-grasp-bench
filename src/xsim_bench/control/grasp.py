"""Open-loop pick plan shared by every simulator.

The plan is a per-control-step table of joint position targets and finger targets, computed once from the
cube pose with the bench IK. Every simulator receives exactly the same command sequence, so differences in
the outcome come from physics, asset conversion and actuation, not from the controller.

Phases: settle (hold home) -> pregrasp (joint-space minimum-jerk) -> descend (straight vertical line) ->
close (fingers ramp shut) -> lift (straight vertical line) -> hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..kinematics import KinematicTree
from ..kinematics.ik import IkParams, solve_ik
from ..robot import ARM_JOINTS, HOME_Q, TCP_BODY, TCP_OFFSET
from ..task import TaskSpec, grasp_rotation, wrap_grasp_yaw

PHASES = ("settle", "pregrasp", "descend", "close", "lift", "hold")


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def plan_waypoints(tree: KinematicTree, spec: TaskSpec, x: float, y: float, yaw: float, params=IkParams()):
    """IK chain home -> pregrasp -> grasp -> lift for a top-down grasp at TCP yaw ``yaw``.

    Returns (ok, {phase: q}, info).
    """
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


@dataclass(frozen=True)
class GraspPlan:
    pose: np.ndarray  # cube (x, y, yaw) it was planned for
    grasp_yaw: float  # TCP yaw used
    q_targets: np.ndarray  # (n_steps, 9): arm targets + finger targets, applied at each control step
    tcp_targets: np.ndarray  # (n_steps, 3): FK of q_targets
    phase: np.ndarray  # (n_steps,) phase index into PHASES
    phase_end: dict  # phase name -> index of its last control step
    control_dt: float

    @property
    def n_steps(self) -> int:
        return len(self.q_targets)


def _line_segment(tree, active, q_start, p_start, p_end, R, n, params):
    """IK along a straight TCP line with minimum-jerk timing, each step seeded by the previous one."""
    qs = []
    q = q_start.copy()
    for i in range(1, n + 1):
        p = p_start + min_jerk(i / n) * (p_end - p_start)
        r = solve_ik(tree, TCP_BODY, TCP_OFFSET, p, R, q, active, q_rest=HOME_Q, params=params)
        if not r.converged:
            return None
        q = r.q
        qs.append(q.copy())
    return qs


def plan_grasp(tree: KinematicTree, spec: TaskSpec, pose, params=IkParams()) -> tuple[GraspPlan | None, dict]:
    x, y, cube_yaw = (float(v) for v in pose)
    yaw = wrap_grasp_yaw(cube_yaw)
    ok, wps, info = plan_waypoints(tree, spec, x, y, yaw, params)
    if not ok:
        return None, {"reason": "ik", **info}
    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]
    R = grasp_rotation(yaw)
    z0 = spec.cube_half
    p_pre = np.array([x, y, z0 + spec.pregrasp_height])
    p_grasp = np.array([x, y, z0])
    p_lift = np.array([x, y, z0 + spec.lift_height])
    n = {k: int(round(v / spec.control_dt)) for k, v in spec.durations.items()}
    if tuple(n) != PHASES:
        raise ValueError(f"durations must list phases in order {PHASES}")

    home = HOME_Q.copy()
    home[7:] = spec.gripper_open
    rows: list[np.ndarray] = []
    phase: list[int] = []

    def add(q, k):
        rows.append(np.asarray(q, dtype=float).copy())
        phase.append(k)

    for _ in range(n["settle"]):
        add(home, 0)
    for i in range(1, n["pregrasp"] + 1):
        add(home + min_jerk(i / n["pregrasp"]) * (wps["pregrasp"] - home), 1)
    descend = _line_segment(tree, active, wps["pregrasp"], p_pre, p_grasp, R, n["descend"], params)
    if descend is None:
        return None, {"reason": "ik", "failed_at": "descend"}
    for q in descend:
        add(q, 2)
    q_grasp = rows[-1].copy()
    for i in range(1, n["close"] + 1):
        q = q_grasp.copy()
        q[7:] = spec.gripper_open + min_jerk(i / n["close"]) * (spec.gripper_closed - spec.gripper_open)
        add(q, 3)
    q_closed = rows[-1].copy()
    lift = _line_segment(tree, active, q_closed, p_grasp, p_lift, R, n["lift"], params)
    if lift is None:
        return None, {"reason": "ik", "failed_at": "lift"}
    for q in lift:
        q = q.copy()
        q[7:] = spec.gripper_closed
        add(q, 4)
    for _ in range(n["hold"]):
        add(rows[-1], 5)

    q_targets = np.array(rows)
    tcp = np.array([tree.frame(tree.forward(q), TCP_BODY, TCP_OFFSET)[0] for q in q_targets])
    ph = np.array(phase)
    phase_end = {name: int(np.flatnonzero(ph == k)[-1]) for k, name in enumerate(PHASES)}
    plan = GraspPlan(pose=np.array([x, y, cube_yaw]), grasp_yaw=yaw, q_targets=q_targets, tcp_targets=tcp,
                     phase=ph, phase_end=phase_end, control_dt=spec.control_dt)
    return plan, info


def save_plans(path, plans: dict[int, GraspPlan]) -> None:
    """Write plans losslessly (float64 arrays) so another machine can replay exactly the same commands."""
    import json

    arrays = {}
    for i, p in plans.items():
        arrays[f"{i}_pose"] = np.asarray(p.pose, dtype=float)
        arrays[f"{i}_q_targets"] = p.q_targets
        arrays[f"{i}_tcp_targets"] = p.tcp_targets
        arrays[f"{i}_phase"] = p.phase
        arrays[f"{i}_meta"] = np.array(json.dumps({"grasp_yaw": p.grasp_yaw, "phase_end": p.phase_end,
                                                   "control_dt": p.control_dt}))
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_plans(path) -> dict[int, GraspPlan]:
    import json

    with np.load(path, allow_pickle=False) as z:
        idx = sorted({int(k.split("_", 1)[0]) for k in z.files})
        plans = {}
        for i in idx:
            meta = json.loads(str(z[f"{i}_meta"]))
            plans[i] = GraspPlan(pose=z[f"{i}_pose"], grasp_yaw=meta["grasp_yaw"], q_targets=z[f"{i}_q_targets"],
                                 tcp_targets=z[f"{i}_tcp_targets"], phase=z[f"{i}_phase"],
                                 phase_end=meta["phase_end"], control_dt=meta["control_dt"])
    return plans
