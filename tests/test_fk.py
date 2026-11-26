import numpy as np

from xsim_bench.robot import HOME_Q
from xsim_bench.spatial import rotation_angle


def test_rotations_are_proper(panda_tree):
    fk = panda_tree.forward(HOME_Q)
    for R in fk.rot:
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_fingers_open_symmetrically(panda_tree, panda_model):
    q = HOME_Q.copy()
    q[7:] = 0.04
    fk = panda_tree.forward(q)
    hand = panda_model.body_index("hand")
    left, right = panda_model.body_index("left_finger"), panda_model.body_index("right_finger")
    local_l = fk.rot[hand].T @ (fk.pos[left] - fk.pos[hand])
    local_r = fk.rot[hand].T @ (fk.pos[right] - fk.pos[hand])
    assert np.allclose(local_l, [0.0, 0.04, 0.0584], atol=1e-12)
    assert np.allclose(local_r, [0.0, -0.04, 0.0584], atol=1e-12)


def test_matches_mujoco_on_random_samples(panda_tree, panda_model, mj):
    mujoco, m = mj
    d = mujoco.MjData(m)
    qs = panda_tree.sample_q(200, np.random.default_rng(3))
    for q in qs:
        fk = panda_tree.forward(q)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        assert np.max(np.abs(fk.pos - d.xpos[1:])) < 1e-12
        for i in range(len(panda_model.bodies)):
            assert rotation_angle(fk.rot[i], d.xmat[i + 1].reshape(3, 3)) < 1e-12
        assert np.max(np.abs(fk.joint_anchor - d.xanchor)) < 1e-12
        assert np.max(np.abs(fk.joint_axis - d.xaxis)) < 1e-12
