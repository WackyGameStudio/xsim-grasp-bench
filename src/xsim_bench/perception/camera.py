"""Shared pinhole camera geometry and depth unprojection across MuJoCo, Isaac Sim, and ROS 2 (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    name: str = "overhead_cam"
    width: int = 640
    height: int = 480
    fovy_deg: float = 45.0
    eye: tuple[float, float, float] = (0.85, 0.0, 0.72)
    lookat: tuple[float, float, float] = (0.50, 0.0, 0.03)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    horizontal_aperture_mm: float = 20.955  # USD standard 35 mm filmback half-frame

    @property
    def fx(self) -> float:
        return (self.height / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    def usd_focal_length_mm(self) -> float:
        fovx = 2.0 * math.atan(math.tan(math.radians(self.fovy_deg) / 2.0) * self.width / self.height)
        return self.horizontal_aperture_mm / 2.0 / math.tan(fovx / 2.0)


DEFAULT_CAMERA = CameraSpec()


def intrinsics_matrix(spec: CameraSpec = DEFAULT_CAMERA) -> np.ndarray:
    """3x3 pinhole intrinsic matrix K in pixel-center coordinates."""
    return np.array(
        [
            [spec.fx, 0.0, spec.cx],
            [0.0, spec.fy, spec.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def extrinsics_world_from_opt(spec: CameraSpec = DEFAULT_CAMERA) -> np.ndarray:
    """4x4 homogeneous transform T_world_opt (optical frame: +X right, +Y down, +Z forward)."""
    eye = np.asarray(spec.eye, dtype=float)
    lookat = np.asarray(spec.lookat, dtype=float)
    up_hint = np.asarray(spec.up, dtype=float)

    z_opt = lookat - eye
    z_opt = z_opt / np.linalg.norm(z_opt)
    x_opt = np.cross(z_opt, up_hint)
    norm_x = np.linalg.norm(x_opt)
    if norm_x < 1e-9:
        raise ValueError("Camera forward direction is collinear with up vector")
    x_opt = x_opt / norm_x
    y_opt = np.cross(z_opt, x_opt)
    y_opt = y_opt / np.linalg.norm(y_opt)

    T = np.eye(4, dtype=float)
    T[:3, 0] = x_opt
    T[:3, 1] = y_opt
    T[:3, 2] = z_opt
    T[:3, 3] = eye
    return T


def mujoco_xyaxes(spec: CameraSpec = DEFAULT_CAMERA) -> np.ndarray:
    """6-vector (x_axis, y_axis) for MuJoCo <camera xyaxes='...'/> (OpenGL: +X right, +Y up, -Z forward)."""
    T = extrinsics_world_from_opt(spec)
    x_gl = T[:3, 0]
    y_gl = -T[:3, 1]
    return np.concatenate([x_gl, y_gl])


def unproject_depth(
    depth_m: np.ndarray,
    K: np.ndarray,
    T_world_opt: np.ndarray,
    mask: np.ndarray | None = None,
    min_depth: float = 0.05,
    max_depth: float = 3.0,
) -> np.ndarray:
    """Unproject metric Z depth image to (N, 3) 3D points in robot base/world frame."""
    depth = np.asarray(depth_m, dtype=float)
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    vs, us = np.nonzero(valid)
    if us.size == 0:
        return np.empty((0, 3), dtype=float)

    z = depth[vs, us]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts_opt = np.stack([x, y, z], axis=1)
    R = T_world_opt[:3, :3]
    t = T_world_opt[:3, 3]
    return pts_opt @ R.T + t


def project_points(
    pts_world: np.ndarray,
    K: np.ndarray,
    T_world_opt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into pixel coordinates (N, 2) and optical depth (N,)."""
    pts = np.asarray(pts_world, dtype=float)
    R = T_world_opt[:3, :3]
    t = T_world_opt[:3, 3]
    pts_opt = (pts - t) @ R
    z = pts_opt[:, 2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = fx * (pts_opt[:, 0] / z) + cx
    v = fy * (pts_opt[:, 1] / z) + cy
    return np.stack([u, v], axis=1), z
