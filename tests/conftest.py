import pytest

from xsim_bench.kinematics import KinematicTree, load_mjcf
from xsim_bench.robot import PANDA_MJCF


@pytest.fixture(scope="session")
def panda_model():
    return load_mjcf(PANDA_MJCF)


@pytest.fixture(scope="session")
def panda_tree(panda_model):
    return KinematicTree(panda_model)


@pytest.fixture(scope="session")
def mj():
    """(mujoco module, MjModel) — tests using it are skipped when MuJoCo is not installed."""
    mujoco = pytest.importorskip("mujoco")
    return mujoco, mujoco.MjModel.from_xml_path(str(PANDA_MJCF))
