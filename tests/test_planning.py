from __future__ import annotations

import numpy as np
import pytest

from xsim_bench.planning import is_segment_valid, is_state_valid, min_obstacle_clearance, plan_birrt, plan_pick_place
from xsim_bench.robot import HOME_Q
from xsim_bench.task import ObstacleSpec, PickPlaceSpec, default_dims_for_shape


def test_collision_checker_detects_obstacle_and_clears_home(panda_tree) -> None:
    obs = ObstacleSpec()
    assert is_state_valid(panda_tree, HOME_Q, obs)
    assert min_obstacle_clearance(panda_tree, HOME_Q, obs) > 0.10

    # Pose near obstacle (0.50, 0.00, 0.09) should be flagged invalid.
    from xsim_bench.kinematics.ik import solve_ik
    from xsim_bench.robot import ARM_JOINTS, TCP_BODY, TCP_OFFSET
    from xsim_bench.task import grasp_rotation

    active = [panda_tree.model.joint_names.index(j) for j in ARM_JOINTS]
    r = solve_ik(panda_tree, TCP_BODY, TCP_OFFSET, np.array([0.50, 0.0, 0.09]), grasp_rotation(0.0), HOME_Q, active)
    assert r.converged
    assert not is_state_valid(panda_tree, r.q, obs)
    assert min_obstacle_clearance(panda_tree, r.q, obs) < 0.0


def test_birrt_clears_obstacle_barrier(panda_tree) -> None:
    obs = ObstacleSpec()
    from xsim_bench.kinematics.ik import solve_ik
    from xsim_bench.robot import ARM_JOINTS, TCP_BODY, TCP_OFFSET
    from xsim_bench.task import grasp_rotation

    active = [panda_tree.model.joint_names.index(j) for j in ARM_JOINTS]
    q_left = solve_ik(panda_tree, TCP_BODY, TCP_OFFSET, np.array([0.50, -0.16, 0.24]), grasp_rotation(0.0), HOME_Q, active).q
    q_right = solve_ik(panda_tree, TCP_BODY, TCP_OFFSET, np.array([0.50, 0.16, 0.24]), grasp_rotation(0.0), HOME_Q, active).q

    path = plan_birrt(panda_tree, q_left, q_right, obs, carried_radius=0.04, seed=0)
    assert path is not None
    for a, b in zip(path[:-1], path[1:]):
        assert is_segment_valid(panda_tree, a, b, obs, carried_radius=0.04)


@pytest.mark.parametrize("shape", ["cube", "cylinder", "box"])
def test_mujoco_pick_place_all_shapes_succeed_without_obstacle_hit(panda_tree, shape: str) -> None:
    pytest.importorskip("mujoco")
    from xsim_bench.backends import make_backend
    from xsim_bench.experiments.m1 import run_pick_place_episode

    spec = PickPlaceSpec(object_shape=shape, object_dims=default_dims_for_shape(shape))
    be = make_backend("mujoco", spec)
    try:
        plan, info = plan_pick_place(panda_tree, spec, (0.50, -0.15, 0.20), use_rrt=True, seed=0)
        assert plan is not None, info
        ep = run_pick_place_episode(be, spec, plan, index=0, tree=panda_tree)
        assert not ep["obstacle_hit"], ep
        assert ep["held_after_transit"], ep
        assert ep["held_before_open"], ep
        assert ep["pre_open_tcp_dist_mm"] < 25.0, ep
        assert abs(ep["final_z_mm"] - spec.cube_half * 1e3) < 6.0, ep
        assert ep["success"], ep
    finally:
        be.close()
