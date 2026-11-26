import numpy as np
import pytest

from xsim_bench.kinematics import load_mjcf
from xsim_bench.robot import ARM_JOINTS, FINGER_JOINTS


def test_structure(panda_model):
    assert panda_model.body_names == (
        "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger",
    )
    assert panda_model.joint_names == ARM_JOINTS + FINGER_JOINTS


def test_default_classes_resolved(panda_model):
    j = {jt.name: jt for jt in panda_model.joints}
    assert j["joint1"].range == pytest.approx((-2.8973, 2.8973))  # from class "panda"
    assert j["joint2"].range == pytest.approx((-1.7628, 1.7628))  # element override
    assert j["finger_joint1"].type == "slide"  # from class "finger"
    assert np.allclose(j["finger_joint1"].axis, [0, 1, 0])
    assert j["finger_joint1"].range == pytest.approx((0.0, 0.04))
    assert all(jt.armature == 0.1 and jt.damping == 1.0 for jt in panda_model.joints)


def test_matches_mujoco_compiled_model(panda_model, mj):
    mujoco, m = mj
    assert m.nbody == len(panda_model.bodies) + 1  # + world
    for i, jt in enumerate(panda_model.joints):
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) == jt.name
        assert np.allclose(m.jnt_range[i], jt.range, atol=1e-12)
        assert np.allclose(m.jnt_axis[i], jt.axis, atol=1e-12)
        assert np.allclose(m.jnt_pos[i], jt.pos, atol=1e-12)
        assert m.dof_armature[m.jnt_dofadr[i]] == pytest.approx(jt.armature)
        assert m.dof_damping[m.jnt_dofadr[i]] == pytest.approx(jt.damping)
    for i, b in enumerate(panda_model.bodies, start=1):
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) == b.name
        assert m.body_parentid[i] == b.parent + 1
        assert np.allclose(m.body_pos[i], b.pos, atol=1e-12)
        q = m.body_quat[i]
        assert np.allclose(q, b.quat, atol=1e-7) or np.allclose(q, -b.quat, atol=1e-7)
        assert m.body_mass[i] == pytest.approx(b.inertial.mass, rel=1e-12)
        assert np.allclose(m.body_ipos[i], b.inertial.pos, atol=1e-12)
        assert np.allclose(np.sort(m.body_inertia[i]), b.inertial.principal_moments(), rtol=1e-9, atol=1e-15)


def _write(tmp_path, body: str, compiler: str = "") -> str:
    p = tmp_path / "m.xml"
    p.write_text(f"<mujoco>{compiler}<worldbody>{body}</worldbody></mujoco>", encoding="utf-8")
    return str(p)


def test_degree_ranges_are_converted(tmp_path):
    m = load_mjcf(_write(tmp_path, '<body name="b"><joint name="j" range="-90 90"/>'
                                   '<inertial mass="1" diaginertia="1 1 1"/></body>'))
    assert m.joints[0].range == pytest.approx((-np.pi / 2, np.pi / 2))


@pytest.mark.parametrize("body", [
    '<body name="b" euler="0 0 1"/>',
    '<body name="b"><freejoint/></body>',
    '<body name="b"><joint name="j" type="ball"/></body>',
    '<body name="b"><joint name="j" ref="0.1"/></body>',
])
def test_unsupported_features_raise(tmp_path, body):
    with pytest.raises(NotImplementedError):
        load_mjcf(_write(tmp_path, body))
