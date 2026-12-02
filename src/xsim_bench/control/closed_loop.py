"""Closed-loop contact-aware grasp execution using real-time finger force and gap feedback."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from ..control.grasp import PHASES, GraspPlan
from ..episode import LIFTED_AT_SOME_POINT, UNSTABLE_SPEED
from ..kinematics import KinematicTree
from ..robot import TCP_BODY, TCP_OFFSET
from ..spatial import quat_to_mat, rotation_angle
from ..task import TaskSpec


def _tcp(tree: KinematicTree, q: np.ndarray):
    return tree.frame(tree.forward(q), TCP_BODY, TCP_OFFSET)


def run_closed_loop_episode(
    backend,
    tree: KinematicTree,
    spec: TaskSpec,
    plan: GraspPlan,
    index: int = 0,
    contact_threshold_n: float = 0.20,
    squeeze_step_m: float = 0.002,
    extra_close_steps: int = 12,
    compliant_substeps: int = 2,
) -> dict:
    """Execute ``plan`` with closed-loop contact confirmation and slip-mitigating compliant lift."""
    q0 = plan.q_targets[0]
    backend.reset(plan.pose, q0)
    s0 = backend.state()
    init_h = hashlib.sha256(
        b"".join(np.ascontiguousarray(a, dtype=float).tobytes() for a in (s0.q, s0.cube_pos, s0.cube_quat))
    ).hexdigest()

    e = plan.phase_end
    phase_idx = plan.phase
    close_phase = PHASES.index("close")
    lift_phase = PHASES.index("lift")
    hold_phase = PHASES.index("hold")

    qs_list: list[np.ndarray] = []
    cube_list: list[np.ndarray] = []
    quat_list: list[np.ndarray] = []
    phase_hist: list[int] = []
    max_contact_n = 0.0
    squeeze_events = 0
    slip_mitigations = 0
    unstable = False

    t0 = time.perf_counter()
    prev_arm = plan.q_targets[0, :7].copy()

    def _step_and_record(q_cmd: np.ndarray, ph: int) -> bool:
        nonlocal max_contact_n, unstable
        backend.step(q_cmd)
        s = backend.state()
        qs_list.append(s.q)
        cube_list.append(s.cube_pos)
        quat_list.append(s.cube_quat)
        phase_hist.append(ph)
        if s.finger_contact_force is not None:
            max_contact_n = max(max_contact_n, float(np.sum(s.finger_contact_force)))
        diverged = getattr(backend, "diverged", lambda: False)()
        if diverged or not (np.all(np.isfinite(s.q)) and np.all(np.isfinite(s.cube_pos))):
            unstable = True
            return False
        return True

    for k in range(plan.n_steps):
        ph = int(phase_idx[k])
        q_cmd = plan.q_targets[k].copy()
        s_now = backend.state()

        if ph in (lift_phase, hold_phase):
            # Clamp fingers firmly and slow arm increment if contact becomes asymmetric/weak.
            q_cmd[7:] = spec.gripper_closed
            if s_now.finger_contact_force is not None:
                f_l, f_r = float(s_now.finger_contact_force[0]), float(s_now.finger_contact_force[1])
                f_tot = f_l + f_r
                asym = abs(f_l - f_r) / max(f_tot, 1e-6)
                if ph == lift_phase and (min(f_l, f_r) < contact_threshold_n or asym > 0.55):
                    slip_mitigations += 1
                    for sub in range(1, compliant_substeps + 1):
                        q_blend = q_cmd.copy()
                        q_blend[:7] = prev_arm + (sub / compliant_substeps) * (q_cmd[:7] - prev_arm)
                        if not _step_and_record(q_blend, ph):
                            break
                    prev_arm = q_cmd[:7].copy()
                    if unstable:
                        break
                    continue

        if not _step_and_record(q_cmd, ph):
            break
        prev_arm = q_cmd[:7].copy()

        # At the end of close, ensure bilateral contact before lifting.
        if k == e["close"]:
            for _ in range(extra_close_steps):
                s_c = backend.state()
                if s_c.finger_contact_force is not None and float(np.min(s_c.finger_contact_force)) >= contact_threshold_n:
                    break
                squeeze_events += 1
                q_sq = q_cmd.copy()
                q_sq[7:] = np.maximum(0.0, q_sq[7:] - squeeze_step_m)
                if not _step_and_record(q_sq, close_phase):
                    break
            if unstable:
                break

    wall = time.perf_counter() - t0
    if unstable or not qs_list:
        return {
            "schema": "xsim-episode/v1",
            "backend": backend.name,
            "controller": "closed_loop",
            "index": index,
            "pose": [float(v) for v in plan.pose],
            "grasp_yaw": plan.grasp_yaw,
            "wall_s": wall,
            "control_steps": len(qs_list),
            "success": False,
            "failure": "unstable",
        }

    qs = np.asarray(qs_list, dtype=float)
    cube = np.asarray(cube_list, dtype=float)
    cube_quat = np.asarray(quat_list, dtype=float)
    ph_arr = np.asarray(phase_hist, dtype=int)

    speed = np.linalg.norm(np.diff(cube, axis=0), axis=1) / plan.control_dt
    if np.max(speed) > UNSTABLE_SPEED:
        unstable = True

    idx_settle = int(np.flatnonzero(ph_arr == PHASES.index("settle"))[-1])
    idx_close = int(np.flatnonzero(ph_arr == close_phase)[-1])
    idx_hold = len(qs) - 1

    z0 = cube[idx_settle, 2]
    p_close, R_close = _tcp(tree, qs[idx_close])
    p_end, R_end = _tcp(tree, qs[idx_hold])
    rel_close = R_close.T @ (cube[idx_close] - p_close)
    rel_end = R_end.T @ (cube[idx_hold] - p_end)
    rot_in_hand = rotation_angle(
        R_close.T @ quat_to_mat(cube_quat[idx_close]),
        R_end.T @ quat_to_mat(cube_quat[idx_hold]),
    )
    lift = float(cube[idx_hold, 2] - z0)
    max_lift = float(np.max(cube[idx_close:, 2]) - z0)
    centred = float(np.linalg.norm(cube[idx_hold] - p_end))
    finger_gap_end = float(qs[idx_hold, 7] + qs[idx_hold, 8])

    success = (not unstable) and lift >= spec.success_height and centred < spec.success_radius
    if unstable:
        failure = "unstable"
    elif success:
        failure = None
    elif max_lift >= LIFTED_AT_SOME_POINT:
        failure = "dropped" if lift < spec.success_height else "slipped"
    else:
        failure = "not_lifted"

    h = hashlib.sha256()
    h.update(qs.tobytes())
    h.update(cube.tobytes())
    return {
        "schema": "xsim-episode/v1",
        "backend": backend.name,
        "controller": "closed_loop",
        "index": index,
        "pose": [float(v) for v in plan.pose],
        "grasp_yaw": plan.grasp_yaw,
        "wall_s": wall,
        "control_steps": len(qs),
        "success": bool(success),
        "failure": failure,
        "held": bool((not unstable) and lift >= spec.success_height),
        "slip_mm": float(np.linalg.norm(rel_end - rel_close) * 1e3),
        "rot_in_hand_deg": float(np.degrees(rot_in_hand)),
        "lift_mm": lift * 1e3,
        "max_lift_mm": max_lift * 1e3,
        "centre_err_mm": centred * 1e3,
        "finger_gap_end_mm": finger_gap_end * 1e3,
        "max_contact_n": max_contact_n,
        "squeeze_events": squeeze_events,
        "slip_mitigations": slip_mitigations,
        "traj_sha256": h.hexdigest(),
        "init_sha256": init_h,
    }
