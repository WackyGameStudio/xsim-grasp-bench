"""Multi-object Pick-and-Place planner with BiRRT obstacle avoidance (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..control.grasp import min_jerk
from ..kinematics import KinematicTree
from ..kinematics.ik import IkParams, solve_ik
from ..robot import ARM_JOINTS, HOME_Q, TCP_BODY, TCP_OFFSET
from ..task import PickPlaceSpec, grasp_rotation, wrap_grasp_yaw
from .rrt import plan_birrt, time_parameterize

PICK_PLACE_PHASES = (
    "settle",
    "pregrasp",
    "descend",
    "close",
    "lift",
    "transit",
    "place_descend",
    "open",
    "retreat",
)


@dataclass(frozen=True)
class PickPlacePlan:
    pose: np.ndarray  # initial (x, y, yaw)
    place_xy: np.ndarray  # target (x, y)
    grasp_yaw: float
    q_targets: np.ndarray  # (n_steps, 9)
    tcp_targets: np.ndarray  # (n_steps, 3)
    phase: np.ndarray  # (n_steps,)
    phase_end: dict[str, int]
    control_dt: float
    planning_s: float
    used_rrt: bool

    @property
    def n_steps(self) -> int:
        return len(self.q_targets)


def _grasp_yaw_for_shape(shape: str, obj_yaw: float) -> float:
    if shape == "cylinder":
        return 0.0
    if shape == "box":
        # Box dimensions (0.04, 0.07, 0.05): narrow along local X -> grasp_rot(yaw) closes fingers along world X at yaw=0.
        return float((obj_yaw + np.pi / 2.0) % np.pi - np.pi / 2.0)
    return wrap_grasp_yaw(obj_yaw)


def _line_ik(
    tree: KinematicTree,
    active: list[int],
    q_start: np.ndarray,
    p_start: np.ndarray,
    p_end: np.ndarray,
    R: np.ndarray,
    n: int,
    params: IkParams,
) -> list[np.ndarray] | None:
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


def plan_pick_place(
    tree: KinematicTree,
    spec: PickPlaceSpec,
    pick_pose,
    place_xy: tuple[float, float] | None = None,
    use_rrt: bool = True,
    seed: int = 0,
    params: IkParams = IkParams(),
) -> tuple[PickPlacePlan | None, dict]:
    import time

    t0 = time.perf_counter()
    x, y, obj_yaw = (float(v) for v in pick_pose)
    px, py = spec.place_xy if place_xy is None else (float(place_xy[0]), float(place_xy[1]))
    yaw = _grasp_yaw_for_shape(spec.object_shape, obj_yaw)
    active = [tree.model.joint_names.index(j) for j in ARM_JOINTS]

    R_pick = grasp_rotation(yaw)
    R_place = grasp_rotation(0.0)
    z_obj = spec.cube_half
    p_pre = np.array([x, y, z_obj + spec.pregrasp_height])
    p_grasp = np.array([x, y, z_obj])
    p_lift = np.array([x, y, z_obj + spec.lift_height])
    p_place_top = np.array([px, py, z_obj + spec.lift_height])
    p_place = np.array([px, py, z_obj + spec.place_clearance])
    p_retreat = np.array([px, py, z_obj + spec.pregrasp_height])

    home = HOME_Q.copy()
    home[7:] = spec.gripper_open

    r_pre = solve_ik(tree, TCP_BODY, TCP_OFFSET, p_pre, R_pick, home, active, q_rest=HOME_Q, params=params)
    if not r_pre.converged:
        return None, {"reason": "ik", "failed_at": "pregrasp"}

    r_place_top = solve_ik(
        tree, TCP_BODY, TCP_OFFSET, p_place_top, R_place, home, active, q_rest=HOME_Q, params=params
    )
    if not r_place_top.converged:
        return None, {"reason": "ik", "failed_at": "place_top"}

    dt = spec.control_dt
    n_settle = int(round(0.2 / dt))
    n_descend = int(round(0.8 / dt))
    n_close = int(round(0.7 / dt))
    n_lift = int(round(1.1 / dt))
    n_place_desc = int(round(1.1 / dt))
    n_open = int(round(0.5 / dt))
    n_retreat = int(round(0.6 / dt))

    obstacle = spec.obstacle if use_rrt else None
    if use_rrt:
        path_pre = plan_birrt(tree, home, r_pre.q, obstacle, carried_radius=0.0, seed=seed)
        if path_pre is None:
            return None, {"reason": "rrt", "failed_at": "pregrasp"}
        q_pre_traj = time_parameterize(path_pre, dt, max_joint_vel=1.4, min_steps=30)
    else:
        n_pre = int(round(1.4 / dt))
        q_pre_traj = np.array([home + min_jerk(i / n_pre) * (r_pre.q - home) for i in range(1, n_pre + 1)])

    descend = _line_ik(tree, active, q_pre_traj[-1], p_pre, p_grasp, R_pick, n_descend, params)
    if descend is None:
        return None, {"reason": "ik", "failed_at": "descend"}

    q_grasp = descend[-1].copy()
    close_traj = []
    for i in range(1, n_close + 1):
        qc = q_grasp.copy()
        qc[7:] = spec.gripper_open + min_jerk(i / n_close) * (spec.gripper_closed - spec.gripper_open)
        close_traj.append(qc)

    lift = _line_ik(tree, active, close_traj[-1], p_grasp, p_lift, R_pick, n_lift, params)
    if lift is None:
        return None, {"reason": "ik", "failed_at": "lift"}
    for q in lift:
        q[7:] = spec.gripper_closed

    q_lift_end = lift[-1].copy()
    q_place_top_closed = r_place_top.q.copy()
    q_place_top_closed[7:] = spec.gripper_closed
    if use_rrt:
        carried_rad = max(0.065, 0.5 * max(spec.object_dims[:2]) + 0.030)
        path_transit = plan_birrt(
            tree,
            q_lift_end,
            q_place_top_closed,
            obstacle,
            carried_radius=carried_rad,
            max_tilt_rad=0.26,
            seed=seed + 17,
        )
        if path_transit is None:
            return None, {"reason": "rrt", "failed_at": "transit"}
        q_transit_traj = time_parameterize(path_transit, dt, max_joint_vel=0.45, min_steps=110)
    else:
        n_trans = int(round(1.6 / dt))
        q_transit_traj = np.array(
            [q_lift_end + min_jerk(i / n_trans) * (q_place_top_closed - q_lift_end) for i in range(1, n_trans + 1)]
        )

    place_desc = _line_ik(tree, active, q_transit_traj[-1], p_place_top, p_place, R_place, n_place_desc, params)
    if place_desc is None:
        return None, {"reason": "ik", "failed_at": "place_descend"}
    for q in place_desc:
        q[7:] = spec.gripper_closed

    q_at_place = place_desc[-1].copy()
    open_traj = [q_at_place.copy() for _ in range(10)]
    for i in range(1, n_open + 1):
        qo = q_at_place.copy()
        qo[7:] = spec.gripper_closed + min_jerk(i / n_open) * (spec.gripper_open - spec.gripper_closed)
        open_traj.append(qo)

    retreat = _line_ik(tree, active, open_traj[-1], p_place, p_retreat, R_place, n_retreat, params)
    if retreat is None:
        return None, {"reason": "ik", "failed_at": "retreat"}
    for q in retreat:
        q[7:] = spec.gripper_open

    rows: list[np.ndarray] = []
    phases: list[int] = []

    def add_seg(seq, phase_idx: int) -> None:
        for q in seq:
            rows.append(np.asarray(q, dtype=float).copy())
            phases.append(phase_idx)

    add_seg([home] * n_settle, 0)
    add_seg(q_pre_traj, 1)
    add_seg(descend, 2)
    add_seg(close_traj, 3)
    add_seg(lift, 4)
    add_seg(q_transit_traj, 5)
    add_seg(place_desc, 6)
    add_seg(open_traj, 7)
    add_seg(retreat, 8)

    q_targets = np.array(rows, dtype=float)
    tcp = np.array([tree.frame(tree.forward(q), TCP_BODY, TCP_OFFSET)[0] for q in q_targets])
    ph = np.array(phases, dtype=int)
    phase_end = {name: int(np.flatnonzero(ph == k)[-1]) for k, name in enumerate(PICK_PLACE_PHASES)}
    plan = PickPlacePlan(
        pose=np.array([x, y, obj_yaw], dtype=float),
        place_xy=np.array([px, py], dtype=float),
        grasp_yaw=yaw,
        q_targets=q_targets,
        tcp_targets=tcp,
        phase=ph,
        phase_end=phase_end,
        control_dt=dt,
        planning_s=time.perf_counter() - t0,
        used_rrt=use_rrt,
    )
    return plan, {"planning_s": plan.planning_s}
