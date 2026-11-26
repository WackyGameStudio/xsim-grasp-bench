import pytest

pytest.importorskip("mujoco")

from xsim_bench.experiments import k1  # noqa: E402


def test_k1_is_deterministic_and_tight():
    a, _ = k1.run(n=20, seed=1)
    b, _ = k1.run(n=20, seed=1)
    assert a == b  # timing is reported separately, so the summary must be bit-identical
    col = a["columns"]["mujoco"]
    assert col["all_bodies"]["pos_m"]["max"] < 1e-12
    assert col["all_bodies"]["rot_rad"]["max"] < 1e-12
    assert col["tcp_jacobian_abs"]["max"] < 1e-12


def test_k1_seed_changes_samples():
    a, _ = k1.run(n=5, seed=1)
    b, _ = k1.run(n=5, seed=2)
    assert a["q_sha256"] != b["q_sha256"]
