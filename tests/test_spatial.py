import numpy as np

from xsim_bench.spatial import axis_angle_to_mat, mat_to_quat, quat_normalize, quat_to_mat, rotation_angle


def test_quat_mat_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = quat_normalize(rng.normal(size=4))
        q = -q if q[0] < 0 else q
        R = quat_to_mat(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-14)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-14)
        assert np.allclose(mat_to_quat(R), q, atol=1e-12)


def test_axis_angle_matches_quaternion():
    rng = np.random.default_rng(1)
    for _ in range(100):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(-np.pi, np.pi)
        q = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
        assert np.allclose(axis_angle_to_mat(axis, angle), quat_to_mat(q), atol=1e-14)


def test_rotation_angle_resolves_tiny_angles():
    R = axis_angle_to_mat([0.3, -0.4, 0.5], 0.7)
    for tiny in (1e-6, 1e-10, 1e-14):
        Rb = R @ axis_angle_to_mat([1.0, 2.0, 3.0], tiny)
        assert np.isclose(rotation_angle(R, Rb), tiny, rtol=1e-3)
    assert np.isclose(rotation_angle(np.eye(3), axis_angle_to_mat([0, 0, 1], 3.0)), 3.0)
