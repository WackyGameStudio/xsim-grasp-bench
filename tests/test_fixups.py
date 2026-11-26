import math

import pytest

from xsim_bench.isaac.fixups import expected_drives


def test_actuators_parsed_like_mujoco(panda_model, mj):
    mujoco, m = mj
    assert len(panda_model.actuators) == m.nu
    for i, a in enumerate(panda_model.actuators):
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) == a.name
        assert list(m.actuator_gainprm[i][:3]) == pytest.approx(a.gainprm)
        assert list(m.actuator_biasprm[i][:3]) == pytest.approx(a.biasprm)
        assert list(m.actuator_forcerange[i]) == pytest.approx(a.forcerange)
    assert panda_model.tendons[0].joints == (("finger_joint1", 0.5), ("finger_joint2", 0.5))
    assert panda_model.joint_equalities == (("finger_joint1", "finger_joint2"),)


def test_expected_drives(panda_model):
    d = expected_drives(panda_model)
    assert set(d) == {f"joint{i}" for i in range(1, 8)} | {"finger_joint1", "finger_joint2"}
    # Servo kd + passive joint damping 1.0 (target velocity is always 0, so both act as -b * qdot).
    assert (d["joint1"].stiffness, d["joint1"].damping, d["joint1"].max_force) == (4500.0, 451.0, 87.0)
    assert (d["joint7"].stiffness, d["joint7"].damping, d["joint7"].max_force) == (2000.0, 201.0, 12.0)
    assert (d["joint1"].servo_damping, d["joint1"].passive_damping) == (450.0, 1.0)
    assert d["joint1"].kind == "angular" and d["joint1"].armature == 0.1
    # Tendon servo kp 100, kd 10, |F| <= 100 on L = 0.5 q1 + 0.5 q2 -> per finger 50 N/m, 5 N*s/m, 50 N,
    # plus the finger's passive damping 1.0.
    f = d["finger_joint1"]
    assert (f.kind, f.stiffness, f.damping, f.max_force) == ("linear", 50.0, 6.0, 50.0)


def test_usd_values_are_per_degree_for_angular(panda_model):
    d = expected_drives(panda_model)
    u = d["joint1"].usd_values()
    assert u["stiffness"] == pytest.approx(4500.0 * math.pi / 180.0)
    assert u["damping"] == pytest.approx(451.0 * math.pi / 180.0)
    assert d["finger_joint1"].usd_values()["stiffness"] == 50.0
