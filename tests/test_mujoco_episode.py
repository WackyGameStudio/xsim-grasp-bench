from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from xsim_bench.backends import make_backend  # noqa: E402
from xsim_bench.backends.mujoco_backend import finger_to_ctrl  # noqa: E402
from xsim_bench.control.grasp import plan_grasp  # noqa: E402
from xsim_bench.episode import run_episode  # noqa: E402
from xsim_bench.task import TaskSpec  # noqa: E402


@pytest.fixture(scope="module")
def setup(panda_tree):
    spec = TaskSpec()
    return spec, make_backend("mujoco", spec)


def test_every_geom_gets_the_task_friction():
    from dataclasses import replace as dc_replace

    be = make_backend("mujoco", dc_replace(TaskSpec(), friction=0.5))
    # MuJoCo combines contact friction with max(): one geom left at the default 1.0 would override 0.5.
    assert np.all(be.m.geom_friction[:, 0] == 0.5)


def test_gripper_ctrl_mapping():
    assert finger_to_ctrl(0.04) == pytest.approx(255.0)
    assert finger_to_ctrl(0.0) == 0.0
    assert finger_to_ctrl(0.1) == 255.0


def test_reset_places_cube_and_robot(setup):
    spec, be = setup
    q0 = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04])
    be.reset((0.5, 0.1, 0.3), q0)
    s = be.state()
    assert np.allclose(s.q, q0)
    assert np.allclose(s.cube_pos, [0.5, 0.1, spec.cube_half])
    assert np.allclose(s.cube_quat, [np.cos(0.15), 0, 0, np.sin(0.15)])


def test_episode_succeeds_and_is_deterministic(setup, panda_tree):
    spec, be = setup
    plan, _ = plan_grasp(panda_tree, spec, (0.5, 0.0, 0.3))
    a = run_episode(be, panda_tree, spec, plan)
    b = run_episode(be, panda_tree, spec, plan)
    assert a["success"], a
    assert a["traj_sha256"] == b["traj_sha256"]
    assert a["lift_mm"] > 100 and a["push_mm"] < 1.0
    assert 45.0 < a["finger_gap_end_mm"] < 52.0  # fingers stopped by the 50 mm cube
    assert a["held"] and 0.0 <= a["rot_in_hand_deg"] < 180.0
    assert not be.diverged()


def test_divergence_is_reported(setup, panda_tree):
    spec, be = setup
    plan, _ = plan_grasp(panda_tree, spec, (0.5, 0.0, 0.3))
    be.reset(plan.pose, plan.q_targets[0])
    be.d.qvel[:] = 1e12  # force a blow-up; MuJoCo resets the state by itself and only raises a warning
    be.step(plan.q_targets[0])
    assert be.diverged()


def test_empty_grasp_is_not_a_success(setup, panda_tree):
    spec, be = setup
    # Motion planned for a cube 15 cm away from where the cube actually is.
    plan_far, _ = plan_grasp(panda_tree, spec, (0.5, 0.15, 0.0))
    r = run_episode(be, panda_tree, spec, replace(plan_far, pose=np.array([0.5, 0.0, 0.0])))
    assert not r["success"] and r["failure"] == "not_lifted"
