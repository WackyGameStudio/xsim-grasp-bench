import numpy as np

from xsim_bench.control.grasp import PHASES, load_plans, min_jerk, plan_grasp, save_plans
from xsim_bench.robot import TCP_BODY, TCP_OFFSET
from xsim_bench.spatial import rotation_angle
from xsim_bench.task import TaskSpec, grasp_rotation, sample_poses


def test_min_jerk_endpoints():
    assert min_jerk(0.0) == 0.0 and min_jerk(1.0) == 1.0
    s = np.linspace(0, 1, 101)
    assert np.all(np.diff(min_jerk(s)) >= 0)
    assert np.isclose(min_jerk(0.5), 0.5)


def test_plan_shape_and_phases(panda_tree):
    spec = TaskSpec()
    plan, _ = plan_grasp(panda_tree, spec, (0.5, 0.1, 0.4))
    total = sum(spec.durations.values())
    assert plan.n_steps == int(round(total / spec.control_dt))
    assert list(plan.phase_end) == list(PHASES)
    assert np.all(np.diff(plan.phase) >= 0)


def test_plan_hits_task_waypoints(panda_tree):
    spec = TaskSpec()
    x, y, yaw = 0.45, -0.2, 0.3
    plan, _ = plan_grasp(panda_tree, spec, (x, y, yaw))
    e = plan.phase_end
    z0 = spec.cube_half
    assert np.allclose(plan.tcp_targets[e["pregrasp"]], [x, y, z0 + spec.pregrasp_height], atol=1e-4)
    assert np.allclose(plan.tcp_targets[e["descend"]], [x, y, z0], atol=1e-4)
    assert np.allclose(plan.tcp_targets[e["lift"]], [x, y, z0 + spec.lift_height], atol=1e-4)
    _, R = panda_tree.frame(panda_tree.forward(plan.q_targets[e["descend"]]), TCP_BODY, TCP_OFFSET)
    assert rotation_angle(R, grasp_rotation(plan.grasp_yaw)) < 1e-3
    # Straight vertical descent: xy stays on the cube during descend and lift.
    for k in np.flatnonzero((plan.phase == 2) | (plan.phase == 4)):
        assert np.linalg.norm(plan.tcp_targets[k, :2] - [x, y]) < 1e-4
    # Fingers: open until close, closed afterwards.
    assert np.all(plan.q_targets[plan.phase <= 2, 7:] == spec.gripper_open)
    assert np.all(plan.q_targets[plan.phase >= 4, 7:] == spec.gripper_closed)


def test_whole_task_region_plans(panda_tree):
    spec = TaskSpec()
    for pose in sample_poses(spec, 30, 123):
        plan, info = plan_grasp(panda_tree, spec, pose)
        assert plan is not None, info


def test_plan_file_round_trip_is_exact(panda_tree, tmp_path):
    spec = TaskSpec()
    plans = {i: plan_grasp(panda_tree, spec, pose)[0] for i, pose in enumerate(sample_poses(spec, 3, 0))}
    path = tmp_path / "plans.npz"
    save_plans(path, plans)
    back = load_plans(path)
    assert sorted(back) == sorted(plans)
    for i, p in plans.items():
        q = back[i]
        for name in ("pose", "q_targets", "tcp_targets", "phase"):
            a, b = np.asarray(getattr(p, name)), getattr(q, name)
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name
        assert (q.grasp_yaw, q.phase_end, q.control_dt) == (p.grasp_yaw, p.phase_end, p.control_dt)
