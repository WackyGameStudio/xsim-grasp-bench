"""Perception utilities: pinhole camera model, depth unprojection, noise injection, and 3D pose estimation."""

from .camera import (
    DEFAULT_CAMERA,
    CameraSpec,
    extrinsics_world_from_opt,
    intrinsics_matrix,
    mujoco_xyaxes,
    project_points,
    unproject_depth,
)
from .estimator import PoseEstimate, estimate_object_pose
from .noise import DepthNoiseConfig, apply_depth_noise

__all__ = [
    "CameraSpec",
    "DEFAULT_CAMERA",
    "DepthNoiseConfig",
    "PoseEstimate",
    "apply_depth_noise",
    "estimate_object_pose",
    "extrinsics_world_from_opt",
    "intrinsics_matrix",
    "mujoco_xyaxes",
    "project_points",
    "unproject_depth",
]
