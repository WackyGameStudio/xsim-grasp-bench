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
    dq: np.ndarray | None = None  # (9,) joint velocities, rad/s or m/s
    finger_contact_force: np.ndarray | None = None  # (2,) normal contact force magnitudes (N) on left/right fingers


@dataclass(frozen=True)
class RgbdFrame:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray  # (H, W) float32 metric Z depth in optical frame (<=0 invalid)
    mask: np.ndarray  # (H, W) bool target object mask
    K: np.ndarray  # (3, 3) float64 camera intrinsics
    T_world_opt: np.ndarray  # (4, 4) float64 world-from-optical transform (+Z forward, +X right, +Y down)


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
