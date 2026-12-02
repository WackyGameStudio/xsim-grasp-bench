"""Top-face point-cloud 3D object pose estimation from masked RGB-D frames (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backends.base import RgbdFrame
from ..task import wrap_grasp_yaw
from .camera import unproject_depth


@dataclass(frozen=True)
class PoseEstimate:
    pos: np.ndarray  # (3,) estimated object center in world frame (m)
    yaw: float  # estimated grasp yaw in rad
    n_points: int
    n_top_points: int
    valid: bool
    info: dict


def _min_area_rect_angle(xy: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Find oriented 2D bounding rectangle for (N, 2) XY points via rotating calipers over angle grid.

    Returns (center_xy, yaw_rad, (extent_x, extent_y)) where extent_x is aligned with yaw_rad.
    """
    angles = np.linspace(-np.pi / 4.0, np.pi / 4.0, 181, endpoint=False)
    best_area = float("inf")
    best_yaw = 0.0
    best_center = np.mean(xy, axis=0)
    best_extents = (0.0, 0.0)

    for theta in angles:
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, s], [-s, c]])  # world -> local
        rot = xy @ R.T
        lo = rot.min(axis=0)
        hi = rot.max(axis=0)
        ext = hi - lo
        area = float(ext[0] * ext[1])
        if area < best_area:
            best_area = area
            best_yaw = float(theta)
            c_local = 0.5 * (lo + hi)
            best_center = R.T @ c_local
            best_extents = (float(ext[0]), float(ext[1]))

    return best_center, best_yaw, best_extents


def estimate_object_pose(
    frame: RgbdFrame,
    object_height: float = 0.05,
    floor_z_thresh: float = 0.004,
    top_band_m: float = 0.008,
    shape: str = "cube",
) -> PoseEstimate:
    """Estimate (x, y, z_center, yaw) from masked RGB-D depth without oracle pose.

    Filtering to the object's top face (within ``top_band_m`` of the 98th-percentile Z)
    eliminates the front-side bias produced by angled overhead cameras.
    """
    pts = unproject_depth(frame.depth_m, frame.K, frame.T_world_opt, mask=frame.mask)
    if pts.shape[0] < 20:
        return PoseEstimate(
            pos=np.zeros(3, dtype=float),
            yaw=0.0,
            n_points=int(pts.shape[0]),
            n_top_points=0,
            valid=False,
            info={"reason": "too_few_masked_points"},
        )

    above_floor = pts[pts[:, 2] > floor_z_thresh]
    if above_floor.shape[0] < 15:
        return PoseEstimate(
            pos=np.zeros(3, dtype=float),
            yaw=0.0,
            n_points=int(pts.shape[0]),
            n_top_points=0,
            valid=False,
            info={"reason": "too_few_above_floor"},
        )

    z_top = float(np.percentile(above_floor[:, 2], 98.0))
    top_pts = above_floor[above_floor[:, 2] >= (z_top - top_band_m)]
    if top_pts.shape[0] < 10:
        top_pts = above_floor

    xy = top_pts[:, :2]
    if shape == "cylinder":
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        center_xy = 0.5 * (lo + hi)
        yaw = 0.0
        extents = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    else:
        center_xy, rect_yaw, extents = _min_area_rect_angle(xy)
        if shape == "box":
            # Align finger-closing axis with the narrower side of a rectangular box.
            yaw = rect_yaw if extents[0] <= extents[1] else rect_yaw + np.pi / 2.0
            yaw = float((yaw + np.pi / 2.0) % np.pi - np.pi / 2.0)
        else:
            yaw = wrap_grasp_yaw(rect_yaw)

    z_center = max(0.5 * object_height, z_top - 0.5 * object_height)
    pos = np.array([float(center_xy[0]), float(center_xy[1]), float(z_center)], dtype=float)
    return PoseEstimate(
        pos=pos,
        yaw=float(yaw),
        n_points=int(pts.shape[0]),
        n_top_points=int(top_pts.shape[0]),
        valid=True,
        info={"z_top_m": z_top, "extents_m": extents},
    )
