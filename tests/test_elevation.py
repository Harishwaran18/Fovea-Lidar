"""Elevation map fusion, temporal behaviour and memory accounting."""

from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import FoveationConfig, MapConfig
from fovea_lidar.geometry import pack_cell_keys
from fovea_lidar.grid.elevation import ElevationMap
from fovea_lidar.labels import Label
from fovea_lidar.types import PointCloud

from .conftest import make_ground_cloud


def _fov():
    from fovea_lidar.grid.foveation import FoveationLevels

    return FoveationLevels(FoveationConfig(cell_sizes=(0.05, 0.1, 0.5), radii=(10.0, 50.0, 100.0)))


def test_single_frame_statistics():
    cloud, labels = make_ground_cloud(n=30000)
    emap = ElevationMap(_fov())
    snap = emap.update(cloud, labels)
    assert snap.n_cells > 1000
    assert snap.n_points.sum() == len(cloud)
    building = snap.dominant == int(Label.BUILDING)
    assert building.sum() > 50
    assert snap.height[building].mean() > 0.5
    road = snap.dominant == int(Label.ROAD)
    assert np.abs(snap.height[road]).mean() < 0.15
    assert snap.traversable.sum() > 0


def test_ground_surface_follows_a_ramp():
    from fovea_lidar.grid.foveation import FoveationLevels

    emap = ElevationMap(FoveationLevels())
    rng = np.random.default_rng(0)
    xy = rng.uniform(-40, 40, size=(40000, 2))
    z = 0.05 * xy[:, 0]  # 5% ramp
    cloud = PointCloud(np.c_[xy, z].astype(np.float32))
    snap = emap.update(cloud, np.full(len(cloud), int(Label.ROAD), np.uint8))
    assert np.abs(snap.height).max() < 0.25
    slope = snap.slope
    assert 1.5 < float(np.median(slope)) < 4.0  # ~2.86 deg ramp


def test_temporal_fusion_averages_height():
    from fovea_lidar.grid.foveation import FoveationLevels

    emap = ElevationMap(FoveationLevels(), MapConfig(height_ema=0.5))
    rng = np.random.default_rng(1)
    xy = rng.uniform(-20, 20, size=(4000, 2))
    z = np.zeros(len(xy), np.float32)
    labels = np.full(len(xy), int(Label.ROAD), np.uint8)
    emap.update(PointCloud(np.c_[xy, z]), labels)
    # a 1 m wall appears above the same ground (both returns in one sweep)
    mixed = np.c_[np.r_[xy, xy], np.r_[z, z + 1.0]]
    emap.update(PointCloud(mixed.astype(np.float32)), np.r_[labels, labels])
    snap = emap.snapshot()
    assert snap.n_obs.min() >= 2
    assert 0.4 < float(np.median(snap.height)) < 0.6  # EMA halfway between 0 and 1 m


def test_dynamic_evidence_decays():
    from fovea_lidar.grid.foveation import FoveationLevels

    emap = ElevationMap(FoveationLevels(), MapConfig(dynamic_decay=0.5, max_cell_age=100))
    rng = np.random.default_rng(2)
    xy = rng.uniform(-8, 8, size=(3000, 2))
    z = np.zeros(len(xy), np.float32)
    vehicle = np.full(len(xy), int(Label.VEHICLE), np.uint8)
    emap.update(PointCloud(np.c_[xy, z + 1.5]), vehicle)
    first = float(np.median(emap.state["dynamic"]))
    assert first > 0.8
    road = np.full(len(xy), int(Label.ROAD), np.uint8)
    emap.update(PointCloud(np.c_[xy, z]), road)
    second = float(np.median(emap.state["dynamic"]))
    assert second < first


def test_pruning_removes_stale_cells():
    from fovea_lidar.grid.foveation import FoveationLevels

    emap = ElevationMap(FoveationLevels(), MapConfig(max_cell_age=2))
    rng = np.random.default_rng(3)
    xy = rng.uniform(-5, 5, size=(2000, 2))
    z = np.zeros(len(xy), np.float32)
    labels = np.full(len(xy), int(Label.ROAD), np.uint8)
    emap.update(PointCloud(np.c_[xy, z]), labels)
    first = emap.snapshot().n_cells
    far = xy + 60.0
    for _ in range(4):
        emap.update(PointCloud(np.c_[far, z]), labels)
    assert emap.cells_pruned > 0
    assert emap.snapshot().n_cells < first + 5000


def test_recenter_preserves_consistency_and_bounds_memory():
    from fovea_lidar.grid.foveation import FoveationLevels

    emap = ElevationMap(FoveationLevels(), MapConfig(recenter_distance=1.0))
    rng = np.random.default_rng(4)
    for step in range(12):
        xy = rng.uniform(-80, 80, size=(8000, 2)) + np.array([step * 6.0, 0.0])
        z = rng.normal(0, 0.02, len(xy))
        emap.recenter((step * 6.0, 0.0))
        emap.update(PointCloud(np.c_[xy, z].astype(np.float32)), np.full(len(xy), 1, np.uint8))
        keys = emap.state["keys"]
        assert len(np.unique(keys)) == len(keys)
        assert np.all(np.diff(keys) > 0)
        assert np.array_equal(
            pack_cell_keys(emap.state["level"], emap.state["ix"], emap.state["iy"]), keys
        )
    assert np.allclose(emap.origin, [66.0, 0.0])
    radii = np.sqrt(emap.state["cx"] ** 2 + emap.state["cy"] ** 2)
    assert radii.max() <= emap.fov.max_range * 1.45  # square ROI corner


def test_memory_is_smaller_than_uniform_baselines():
    cloud, labels = make_ground_cloud(n=40000)
    emap = ElevationMap(_fov())
    snap = emap.update(cloud, labels)
    stats = snap.stats
    assert stats["memory_bytes"] < stats["uniform_bytes"]
    assert stats["uniform_bytes"] < stats["voxel3d_bytes"]
    assert stats["compression_vs_uniform"] > 2.0
    assert stats["compression_vs_voxel3d"] > 10.0
    assert snap.nbytes == sum(a.nbytes for a in snap.arrays.values())


def test_out_of_range_and_invalid_points_are_rejected():
    from fovea_lidar.grid.foveation import FoveationLevels

    emap = ElevationMap(FoveationLevels())
    pts = np.array([[500.0, 0.0, 0.0], [0.0, 0.0, 50.0], [np.nan, 0.0, 0.0], [1.0, 1.0, 0.0]])
    snap = emap.update(PointCloud(pts.astype(np.float32)))
    assert snap.n_cells == 1


def test_snapshot_roundtrip(tmp_path):
    cloud, labels = make_ground_cloud(n=5000)
    emap = ElevationMap(_fov())
    snap = emap.update(cloud, labels)
    path = tmp_path / "map.npz"
    snap.save(str(path))
    loaded = type(snap).load(str(path))
    assert loaded.n_cells == snap.n_cells
    assert np.allclose(loaded["height"], snap["height"])
    assert loaded.frame_index == snap.frame_index


@pytest.mark.parametrize("bad", [{"ground_resolution": 0.0}, {"ground_ema": 2.0}, {"max_height": -10.0}])
def test_map_config_validation(bad):
    with pytest.raises(ValueError):
        MapConfig(**{**MapConfig().__dict__, **bad})
