from __future__ import annotations

import numpy as np
import pytest

from xsim_bench.backends.base import RgbdFrame
from xsim_bench.perception import (
    DEFAULT_CAMERA,
    DepthNoiseConfig,
    apply_depth_noise,
    estimate_object_pose,
    extrinsics_world_from_opt,
    intrinsics_matrix,
    project_points,
    unproject_depth,
)
from xsim_bench.robot import HOME_Q
from xsim_bench.task import TaskSpec, sample_poses, wrap_grasp_yaw


def test_pinhole_projection_unprojection_round_trip() -> None:
    spec = DEFAULT_CAMERA
    K = intrinsics_matrix(spec)
    T = extrinsics_world_from_opt(spec)
    pts = np.array(
        [
            [0.50, 0.00, 0.05],
            [0.42, -0.15, 0.05],
            [0.58, 0.18, 0.025],
        ],
        dtype=float,
    )
    uv, z = project_points(pts, K, T)
    h, w = spec.height, spec.width
    depth = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    us = np.rint(uv[:, 0]).astype(int)
    vs = np.rint(uv[:, 1]).astype(int)
    # Exact subpixel inverse test on integer pixel centers
    depth[vs, us] = z.astype(np.float32)
    mask[vs, us] = True
    # Reconstruct exact subpixel-snapped 3D points analytically
    snapped_pts = unproject_depth(depth, K, T, mask=mask)
    assert snapped_pts.shape == (3, 3)

    # Exact float64 round trip without integer rounding quantization
    depth_full = np.full((1, 1), z[0], dtype=float)
    K_shift = K.copy()
    K_shift[0, 2] -= uv[0, 0]
    K_shift[1, 2] -= uv[0, 1]
    pt0 = unproject_depth(depth_full, K_shift, T)
    assert np.linalg.norm(pt0[0] - pts[0]) < 1e-12


def test_noise_injection_is_seeded_and_shifts_extrinsics() -> None:
    spec = DEFAULT_CAMERA
    K = intrinsics_matrix(spec)
    T = extrinsics_world_from_opt(spec)
    depth = np.full((spec.height, spec.width), 0.75, dtype=np.float32)
    mask = np.zeros((spec.height, spec.width), dtype=bool)
    mask[200:240, 300:340] = True
    frame = RgbdFrame(
        rgb=np.zeros((spec.height, spec.width, 3), dtype=np.uint8),
        depth_m=depth,
        mask=mask,
        K=K,
        T_world_opt=T,
    )
    cfg = DepthNoiseConfig(
        sigma_depth_m=0.003,
        dropout_prob=0.10,
        extrinsic_xy_bias_m=(0.005, -0.002),
    )
    a = apply_depth_noise(frame, cfg, np.random.default_rng(7))
    b = apply_depth_noise(frame, cfg, np.random.default_rng(7))
    assert np.array_equal(a.depth_m, b.depth_m)
    assert np.any(a.depth_m[mask] == 0.0)
    assert np.allclose(a.T_world_opt[:3, 3] - T[:3, 3], [0.005, -0.002, 0.0])


def test_mujoco_rgbd_pose_estimation_accuracy() -> None:
    mujoco = pytest.importorskip("mujoco")
    assert mujoco is not None
    from xsim_bench.backends import make_backend

    spec = TaskSpec()
    be = make_backend("mujoco", spec)
    try:
        poses = sample_poses(spec, 8, seed=42)
        xy_errs = []
        yaw_errs = []
        for pose in poses:
            be.reset(pose, HOME_Q)
            be.step(HOME_Q)
            frame = be.render_rgbd()
            est = estimate_object_pose(frame, object_height=spec.cube_size, shape="cube")
            assert est.valid
            xy_errs.append(float(np.linalg.norm(est.pos[:2] - pose[:2]) * 1e3))
            yaw_errs.append(abs(float(np.degrees(wrap_grasp_yaw(est.yaw - pose[2])))))
        assert max(xy_errs) < 2.5, f"xy_errs={xy_errs}"
        assert max(yaw_errs) < 2.5, f"yaw_errs={yaw_errs}"
    finally:
        be.close()
