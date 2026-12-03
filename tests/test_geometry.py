from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.geometry import (
    compose_pose,
    fill_nan_pyramid,
    hash_voxels,
    identity_pose,
    invert_pose,
    nan_box_filter,
    pose_from_xy_yaw,
    transform_points,
    voxel_subsample_indices,
    voxelize,
    wrap_angle,
    yaw_from_pose,
)


def test_pose_roundtrip():
    pose = pose_from_xy_yaw(3.0, -2.0, 0.7)
    inv = invert_pose(pose)
    pts = np.random.default_rng(0).normal(size=(100, 3))
    back = transform_points(inv, transform_points(pose, pts))
    assert np.allclose(back, pts, atol=1e-5)
    assert np.allclose(compose_pose(pose, inv), identity_pose(), atol=1e-9)
    assert np.isclose(yaw_from_pose(pose), 0.7)


def test_wrap_angle():
    assert -np.pi <= wrap_angle(5 * np.pi) < np.pi
    assert np.isclose(wrap_angle(np.pi + 0.1), -np.pi + 0.1)


def test_voxelize_groups_points():
    pts = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [1.0, 1.0, 1.0]])
    keys, inverse, counts = voxelize(pts, 0.5)
    assert len(keys) == 2
    assert counts.sum() == 3
    assert inverse[0] == inverse[1] != inverse[2]


def test_hash_voxels_rejects_out_of_range():
    with pytest.raises(ValueError):
        hash_voxels(np.array([-1 << 25]), np.array([0]), np.array([0]))


def test_bilinear_and_nan_helpers():
    grid = np.arange(16, dtype=np.float32).reshape(4, 4)
    grid[1, 1] = np.nan
    filled = fill_nan_pyramid(grid)
    assert not np.isnan(filled).any()
    assert filled.shape == grid.shape
    smooth = nan_box_filter(filled, 1)
    assert not np.isnan(smooth).any()


def test_voxel_subsample_respects_budget():
    pts = np.random.default_rng(1).uniform(-50, 50, size=(50000, 3))
    idx, size = voxel_subsample_indices(pts, max_points=5000)
    assert len(idx) <= 5000
    assert len(np.unique(idx)) == len(idx)
    assert size >= 0.1


def test_transform_points_empty():
    out = transform_points(identity_pose(), np.zeros((0, 3)))
    assert out.shape == (0, 3)
