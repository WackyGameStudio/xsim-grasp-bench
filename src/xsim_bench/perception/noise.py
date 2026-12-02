"""Depth sensor noise and Hand-Eye calibration bias injection for sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backends.base import RgbdFrame
from ..spatial import rot_z


@dataclass(frozen=True)
class DepthNoiseConfig:
    sigma_depth_m: float = 0.0
    dropout_prob: float = 0.0
    extrinsic_xy_bias_m: tuple[float, float] = (0.0, 0.0)
    extrinsic_z_bias_m: float = 0.0
    extrinsic_yaw_bias_rad: float = 0.0


def apply_depth_noise(
    frame: RgbdFrame,
    cfg: DepthNoiseConfig,
    rng: np.random.Generator | None = None,
) -> RgbdFrame:
    """Return a perturbed copy of ``frame`` with sensor noise and Hand-Eye extrinsic bias."""
    rng = np.random.default_rng(0) if rng is None else rng
    depth = np.asarray(frame.depth_m, dtype=np.float32).copy()
    valid = np.isfinite(depth) & (depth > 0.0)

    if cfg.sigma_depth_m > 0.0:
        noise = rng.normal(0.0, cfg.sigma_depth_m, size=depth.shape).astype(np.float32)
        depth[valid] = np.maximum(0.0, depth[valid] + noise[valid])

    if cfg.dropout_prob > 0.0:
        drop = rng.random(size=depth.shape) < cfg.dropout_prob
        depth[drop] = 0.0

    T = np.array(frame.T_world_opt, dtype=float, copy=True)
    if (
        cfg.extrinsic_xy_bias_m != (0.0, 0.0)
        or cfg.extrinsic_z_bias_m != 0.0
        or cfg.extrinsic_yaw_bias_rad != 0.0
    ):
        delta = np.eye(4, dtype=float)
        delta[:3, :3] = rot_z(cfg.extrinsic_yaw_bias_rad)
        delta[0, 3] = float(cfg.extrinsic_xy_bias_m[0])
        delta[1, 3] = float(cfg.extrinsic_xy_bias_m[1])
        delta[2, 3] = float(cfg.extrinsic_z_bias_m)
        T = delta @ T

    return RgbdFrame(
        rgb=frame.rgb,
        depth_m=depth,
        mask=frame.mask,
        K=frame.K,
        T_world_opt=T,
    )
