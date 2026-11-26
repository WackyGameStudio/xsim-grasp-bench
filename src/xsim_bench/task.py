"""Pick task definition shared by every simulator: a cube on the floor (robot base height), top-down grasp."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .spatial import rot_z

# TCP orientation for a top-down grasp at yaw 0: TCP z points down, fingers close along world x.
# This is the TCP orientation of the Menagerie "home" keyframe (rounded to the exact matrix).
GRASP_ROT0 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def grasp_rotation(yaw: float) -> np.ndarray:
    return rot_z(yaw) @ GRASP_ROT0


def wrap_grasp_yaw(cube_yaw: float) -> float:
    """A cube is symmetric under 90 deg turns: pick the grasp yaw in [-45, 45) deg closest to zero."""
    q = np.pi / 2
    return float((cube_yaw + q / 2) % q - q / 2)


@dataclass(frozen=True)
class TaskSpec:
    cube_size: float = 0.05  # m, edge length
    cube_mass: float = 0.1  # kg
    friction: float = 1.0  # sliding friction for cube and finger pads
    region_x: tuple[float, float] = (0.35, 0.65)  # m, robot base frame
    region_y: tuple[float, float] = (-0.25, 0.25)
    region_yaw: tuple[float, float] = (-np.pi / 4, np.pi / 4)
    pregrasp_height: float = 0.10  # TCP above the cube centre
    lift_height: float = 0.15  # cube centre lift target above its start
    success_height: float = 0.10  # cube must end this much above its start
    success_radius: float = 0.02  # cube centre to TCP distance at the end
    gripper_open: float = 0.04  # per-finger opening, m
    gripper_closed: float = 0.0
    # Phase durations (s), in order: settle at home, move to pregrasp, descend, close, lift, hold
    durations: dict = field(default_factory=lambda: {
        "settle": 0.2, "pregrasp": 2.0, "descend": 1.0, "close": 0.8, "lift": 1.2, "hold": 1.0,
    })
    physics_dt: float = 0.002
    control_dt: float = 0.02

    @property
    def cube_half(self) -> float:
        return self.cube_size / 2

    def to_dict(self) -> dict:
        d = asdict(self)
        d["region_x"], d["region_y"], d["region_yaw"] = list(self.region_x), list(self.region_y), list(self.region_yaw)
        return d

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def sample_poses(spec: TaskSpec, n: int, seed: int) -> np.ndarray:
    """(n, 3) cube poses (x, y, yaw) drawn uniformly from the task region."""
    rng = np.random.default_rng(seed)
    lo = np.array([spec.region_x[0], spec.region_y[0], spec.region_yaw[0]])
    hi = np.array([spec.region_x[1], spec.region_y[1], spec.region_yaw[1]])
    return rng.uniform(lo, hi, size=(n, 3))
