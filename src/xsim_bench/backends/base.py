"""Backend interface shared by MuJoCo and Isaac Sim."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class SimState:
    q: np.ndarray  # (9,) arm 7 + fingers 2, in robot.ARM_JOINTS + FINGER_JOINTS order
    cube_pos: np.ndarray  # (3,) world, m
    cube_quat: np.ndarray  # (4,) world, (w, x, y, z)


class Backend(Protocol):
    name: str

    def reset(self, cube_pose, q0) -> None:
        """Robot at q0 (9,), cube resting on the floor at (x, y, yaw); simulation time 0."""

    def step(self, q_target) -> None:
        """Apply joint targets (9,) and advance one control period (physics substeps inside)."""

    def state(self) -> SimState: ...

    def versions(self) -> dict: ...

    def settings(self) -> dict:
        """Simulator-specific parameters that matter for comparison (recorded in the manifest)."""
