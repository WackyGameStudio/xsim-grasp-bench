from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("mujoco")

from xsim_bench.backends import make_backend  # noqa: E402
from xsim_bench.control.closed_loop import run_closed_loop_episode  # noqa: E402
from xsim_bench.control.grasp import plan_grasp  # noqa: E402
from xsim_bench.task import TaskSpec  # noqa: E402


def test_closed_loop_controller_reads_contact_forces_and_succeeds(panda_tree) -> None:
    spec = replace(TaskSpec(), friction=1.0, cube_mass=0.15)
    be = make_backend("mujoco", spec)
    try:
        plan, info = plan_grasp(panda_tree, spec, (0.50, 0.0, 0.20))
        assert plan is not None, info
        res = run_closed_loop_episode(be, panda_tree, spec, plan, index=0)
        assert res["controller"] == "closed_loop"
        assert res["max_contact_n"] > 0.5
        assert res["success"], res
    finally:
        be.close()
