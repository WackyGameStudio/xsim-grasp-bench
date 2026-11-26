import numpy as np

from xsim_bench.robot import TCP_BODY, TCP_OFFSET


def _tcp(tree, q):
    fk = tree.forward(q)
    return tree.frame(fk, TCP_BODY, TCP_OFFSET)


def test_matches_finite_differences(panda_tree):
    rng = np.random.default_rng(7)
    h = 1e-6
    for q in panda_tree.sample_q(20, rng):
        fk = panda_tree.forward(q)
        p, _ = panda_tree.frame(fk, TCP_BODY, TCP_OFFSET)
        jp, jr = panda_tree.point_jacobian(fk, TCP_BODY, p)
        for j in range(panda_tree.nq):
            dq = np.zeros(panda_tree.nq)
            dq[j] = h
            p_plus, R_plus = _tcp(panda_tree, q + dq)
            p_minus, R_minus = _tcp(panda_tree, q - dq)
            assert np.allclose((p_plus - p_minus) / (2 * h), jp[:, j], atol=1e-8)
            W = R_plus @ R_minus.T  # ~ I + skew(2h * omega)
            omega = np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]]) / (4 * h)
            assert np.allclose(omega, jr[:, j], atol=1e-7)


def test_finger_joints_do_not_move_tcp(panda_tree):
    fk = panda_tree.forward(panda_tree.sample_q(1, np.random.default_rng(0))[0])
    p, _ = panda_tree.frame(fk, TCP_BODY, TCP_OFFSET)
    jp, jr = panda_tree.point_jacobian(fk, TCP_BODY, p)
    assert np.all(jp[:, 7:] == 0) and np.all(jr[:, 7:] == 0)


def test_matches_mujoco_mj_jac(panda_tree, mj):
    mujoco, m = mj
    d = mujoco.MjData(m)
    body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for q in panda_tree.sample_q(50, np.random.default_rng(11)):
        fk = panda_tree.forward(q)
        p, _ = panda_tree.frame(fk, TCP_BODY, TCP_OFFSET)
        jp, jr = panda_tree.point_jacobian(fk, TCP_BODY, p)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jac(m, d, jacp, jacr, p, body_id)
        assert np.max(np.abs(jp - jacp)) < 1e-12
        assert np.max(np.abs(jr - jacr)) < 1e-12
