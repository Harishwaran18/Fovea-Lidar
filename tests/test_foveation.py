"""The gap-free / overlap-free projection invariants of the foveated grid."""

from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import FoveationConfig
from fovea_lidar.geometry import pack_cell_keys, unpack_cell_keys
from fovea_lidar.grid.foveation import FoveationLevels


def test_schedule_rejects_non_nested_sizes():
    with pytest.raises(ValueError, match="nested"):
        FoveationConfig(cell_sizes=(0.05, 0.12), radii=(10.0, 100.0))
    with pytest.raises(ValueError):
        FoveationConfig(cell_sizes=(0.05, 0.1), radii=(50.0, 10.0))
    with pytest.raises(ValueError):
        FoveationConfig(cell_sizes=(0.05,), radii=(10.0, 100.0))


def test_cell_size_matches_the_specification():
    fov = FoveationLevels()
    pts = np.array([[9.5, 0.0], [0.0, -9.0], [20.0, 0.0], [30.0, 30.0], [80.0, 0.0], [95.0, 20.0]])
    sizes = fov.assign(pts).size
    assert np.allclose(sizes[:2], 0.05), "5 cm inside 10 m"
    assert np.allclose(sizes[2:4], 0.10), "10 cm between 10 and 50 m"
    assert np.allclose(sizes[4:], 0.50), "50 cm beyond 50 m"


def test_points_are_contained_in_their_cell():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-110, 110, size=(20000, 2))
    fov = FoveationLevels()
    a = fov.assign(pts)
    half = a.size / 2.0
    assert np.all(np.abs(pts[:, 0] - a.center[:, 0]) <= half + 1e-6)
    assert np.all(np.abs(pts[:, 1] - a.center[:, 1]) <= half + 1e-6)


def test_leaf_cells_tile_without_overlap():
    """Each leaf must lie beyond its ring's inner radius, and its parent must not.

    Together those two facts prove the leaves form an exact, non-overlapping
    tiling: a leaf is only chosen when the coarser cell is *not* admissible, so
    no two leaves can share area (they would have to share an ancestor).
    """
    fov = FoveationLevels()
    rng = np.random.default_rng(1)
    pts = rng.uniform(-100, 100, size=(50000, 2))
    a = fov.assign(pts)
    uniq = np.unique(a.keys)
    level, ix, iy = unpack_cell_keys(uniq)
    sizes = fov.cell_sizes[level]
    centre_x = (ix + 0.5) * sizes
    centre_y = (iy + 0.5) * sizes
    d_min = np.maximum(0.0, np.abs(centre_x) - sizes / 2)
    d_min = np.maximum(d_min, np.maximum(0.0, np.abs(centre_y) - sizes / 2))
    inner = np.where(level > 0, fov.radii[np.maximum(level - 1, 0)], 0.0)
    assert np.all(d_min[level > 0] >= inner[level > 0] - 1e-9)
    # the parent cell must NOT be admissible, otherwise this cell is not a leaf
    has_parent = level < fov.n_levels - 1
    parent_size = fov.cell_sizes[np.minimum(level + 1, fov.n_levels - 1)]
    p_ix = np.floor((ix * sizes) / parent_size).astype(np.int64)
    p_iy = np.floor((iy * sizes) / parent_size).astype(np.int64)
    p_cx = (p_ix + 0.5) * parent_size
    p_cy = (p_iy + 0.5) * parent_size
    p_dmin = np.maximum(0.0, np.maximum(np.abs(p_cx) - parent_size / 2, np.abs(p_cy) - parent_size / 2))
    p_inner = np.where(level + 1 > 0, fov.radii[np.maximum(level, 0)], 0.0)
    admissible_parent = p_dmin >= p_inner - 1e-9
    assert not np.any(has_parent & admissible_parent)


def test_keys_are_unique_per_cell():
    fov = FoveationLevels()
    rng = np.random.default_rng(2)
    pts = rng.uniform(-100, 100, size=(30000, 2))
    a = fov.assign(pts)
    keys, inverse = np.unique(a.keys, return_inverse=True)
    assert len(keys) == len(np.unique(keys))
    # points sharing a key must share geometry
    for idx in rng.choice(len(keys), size=min(50, len(keys)), replace=False):
        sel = inverse == idx
        assert len(np.unique(a.size[sel])) == 1
        assert len(np.unique(a.center[sel], axis=0)) == 1


def test_pack_unpack_roundtrip():
    level = np.array([0, 1, 2, 3], np.int8)
    ix = np.array([-1000, 0, 12345, -7], np.int32)
    iy = np.array([5, -99, 0, 54321], np.int32)
    keys = pack_cell_keys(level, ix, iy)
    lv, x, y = unpack_cell_keys(keys)
    assert np.array_equal(lv, level)
    assert np.array_equal(x, ix)
    assert np.array_equal(y, iy)


def test_dense_count_decreases_with_coarser_radii():
    fine = FoveationLevels(FoveationConfig(cell_sizes=(0.05, 0.1, 0.5), radii=(10, 50, 100)))
    coarse = FoveationLevels(FoveationConfig(cell_sizes=(0.1, 0.5), radii=(10, 100)))
    assert fine.dense_cell_count() > coarse.dense_cell_count() > 0


def test_mean_cell_size_is_between_limits():
    fov = FoveationLevels()
    assert fov.finest <= fov.mean_cell_size() <= fov.coarsest
