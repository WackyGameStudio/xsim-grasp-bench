import numpy as np

from xsim_bench.kinematics.ik import solve_ik
from xsim_bench.robot import ARM_JOINTS, HOME_Q, TCP_BODY, TCP_OFFSET
from xsim_bench.spatial import mat_to_rotvec, axis_angle_to_mat, rotation_angle
from xsim_bench.task import GRASP_ROT0, grasp_rotation, wrap_grasp_yaw


def _active(tree):
    return [tree.model.joint_names.index(j) for j in ARM_JOINTS]


def test_rotvec_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(0, np.pi - 1e-3)
        assert np.allclose(mat_to_rotvec(axis_angle_to_mat(axis, angle)), axis * angle, atol=1e-10)
    assert np.allclose(mat_to_rotvec(np.eye(3)), 0)
    v = mat_to_rotvec(axis_angle_to_mat([0, 0, 1], np.pi))
    assert np.isclose(np.linalg.norm(v), np.pi) and np.allclose(np.abs(v), [0, 0, np.pi])


def test_home_tcp_is_the_yaw0_grasp_orientation(panda_tree):
    _, R = panda_tree.frame(panda_tree.forward(HOME_Q), TCP_BODY, TCP_OFFSET)
    assert rotation_angle(R, GRASP_ROT0) < 1e-3


def test_ik_recovers_poses_of_random_configurations(panda_tree):
    """Targets = FK of random full-range configurations, so every target is reachable.

    Measured (seed 5, 50 targets): 35 solved from the home seed, 46 with up to 5 extra random seeds. Joint
    limits make some full-range poses hard to reach from far away; the task region is covered by K2.
    """
    active = _active(panda_tree)
    restarts = panda_tree.sample_q(5, np.random.default_rng(99))
    from_home = with_restarts = 0
    for q_true in panda_tree.sample_q(50, np.random.default_rng(5)):
        q_true[7:] = 0.02
        p, R = panda_tree.frame(panda_tree.forward(q_true), TCP_BODY, TCP_OFFSET)
        r = solve_ik(panda_tree, TCP_BODY, TCP_OFFSET, p, R, HOME_Q, active)
        from_home += r.converged
        for seed in restarts:
            if r.converged:
                break
            seed = seed.copy()
            seed[7:] = 0.02
            r = solve_ik(panda_tree, TCP_BODY, TCP_OFFSET, p, R, seed, active, q_rest=seed)
        if r.converged:
            with_restarts += 1
            p2, R2 = panda_tree.frame(panda_tree.forward(r.q), TCP_BODY, TCP_OFFSET)
            assert np.linalg.norm(p2 - p) < 1e-5 and rotation_angle(R2, R) < 1e-4
            assert np.all(r.q[active] >= panda_tree.lower[active]) and np.all(r.q[active] <= panda_tree.upper[active])
    assert from_home >= 33 and with_restarts >= 45


def test_ik_does_not_touch_inactive_joints(panda_tree):
    q0 = HOME_Q.copy()
    q0[7:] = 0.013
    r = solve_ik(panda_tree, TCP_BODY, TCP_OFFSET, [0.5, 0.1, 0.2], grasp_rotation(0.3), q0, _active(panda_tree))
    assert r.converged
    assert np.all(r.q[7:] == 0.013)


def test_wrap_grasp_yaw():
    for yaw, expected in [(0.0, 0.0), (np.pi / 2, 0.0), (0.6, 0.6), (-0.9, -0.9 + np.pi / 2), (np.pi / 4 + 0.1, -np.pi / 4 + 0.1)]:
        assert np.isclose(wrap_grasp_yaw(yaw), expected)
