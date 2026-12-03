"""Geometry-only baseline segmenter.

No learning: ground seeds from a coarse minimum grid, then connected components
on a top-down voxel graph (8-neighbour), then a handful of shape rules (height
span, footprint, aspect ratio, density, intensity). It needs no checkpoint and
provides the non-learned reference for the accuracy benchmark.
"""

from __future__ import annotations

import numpy as np

from ..geometry import fill_nan_pyramid, nan_box_filter
from ..labels import Label
from ..types import PointCloud


def _ground_grid(x: np.ndarray, y: np.ndarray, z: np.ndarray, block: float) -> tuple[np.ndarray, float, float]:
    nbx = int(np.ceil((x.max() - x.min()) / block)) + 3
    nby = int(np.ceil((y.max() - y.min()) / block)) + 3
    x0 = np.min(x) - block
    y0 = np.min(y) - block
    bx = np.floor((x - x0) / block).astype(np.int64)
    by = np.floor((y - y0) / block).astype(np.int64)
    grid: np.ndarray = np.full((nbx, nby), np.inf, dtype=np.float64)
    np.minimum.at(grid, (bx, by), z)
    grid = np.where(np.isfinite(grid), grid, np.nan)
    grid = nan_box_filter(grid, 1)
    grid = fill_nan_pyramid(grid)
    return nan_box_filter(grid, 1), x0, y0


def _cluster_2d(x: np.ndarray, y: np.ndarray, cell: float, max_iters: int = 64) -> np.ndarray:
    """8-connected clustering on a 2D lattice (vectorised label propagation)."""
    x0, y0 = np.min(x), np.min(y)
    ix = np.floor((x - x0) / cell).astype(np.int64)
    iy = np.floor((y - y0) / cell).astype(np.int64)
    ny = int(np.max(iy)) + 2
    keys = ix * ny + iy
    uniq, inverse = np.unique(keys, return_inverse=True)
    sorted_keys = uniq  # np.unique returns sorted keys
    m = len(uniq)
    offsets = np.array([-ny - 1, -ny, -ny + 1, -1, 1, ny - 1, ny, ny + 1], dtype=np.int64)
    neighbours = np.full((len(offsets), m), -1, dtype=np.int64)
    for k, off in enumerate(offsets):
        target = uniq + off
        pos = np.clip(np.searchsorted(sorted_keys, target), 0, m - 1)
        found = sorted_keys[pos] == target
        neighbours[k, found] = pos[found]
    labels = np.arange(m, dtype=np.int64)
    for _ in range(max_iters):
        prev = labels.copy()
        for k in range(len(offsets)):
            nb = neighbours[k]
            ok = nb >= 0
            labels[ok] = np.minimum(labels[ok], labels[nb[ok]])
        if np.array_equal(labels, prev):
            break
    _, comp = np.unique(labels, return_inverse=True)
    return comp[inverse]


def segment_classical(
    cloud: PointCloud,
    ground_block: float = 2.0,
    ground_tolerance: float = 0.18,
    cluster_cell: float = 0.75,
) -> np.ndarray:
    xyz = cloud.xyz.astype(np.float64)
    n = len(xyz)
    labels = np.full(n, int(Label.UNKNOWN), dtype=np.uint8)
    if n == 0:
        return labels
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    intensity = cloud.intensity if cloud.intensity is not None else np.full(n, 0.3, np.float32)

    grid, x0, y0 = _ground_grid(x, y, z, ground_block)
    bx = np.clip(np.floor((x - x0) / ground_block).astype(np.int64), 0, grid.shape[0] - 1)
    by = np.clip(np.floor((y - y0) / ground_block).astype(np.int64), 0, grid.shape[1] - 1)
    height = z - grid[bx, by]

    ground_mask = height <= ground_tolerance
    raised = height > 0.06
    labels[ground_mask & (intensity < 0.22)] = int(Label.ROAD)
    labels[ground_mask & raised & (intensity >= 0.22)] = int(Label.SIDEWALK)
    labels[ground_mask & ~raised & (intensity >= 0.22)] = int(Label.TERRAIN)

    above = ~ground_mask
    if not above.any():
        return labels
    pts = xyz[above]
    comp = _cluster_2d(pts[:, 0], pts[:, 1], cluster_cell)
    m = int(np.max(comp)) + 1

    count = np.bincount(comp, minlength=m).astype(np.float64)
    xmin = np.full(m, np.inf)
    xmax = np.full(m, -np.inf)
    ymin = np.full(m, np.inf)
    ymax = np.full(m, -np.inf)
    zmin = np.full(m, np.inf)
    zmax = np.full(m, -np.inf)
    isum = np.zeros(m)
    np.minimum.at(xmin, comp, pts[:, 0])
    np.maximum.at(xmax, comp, pts[:, 0])
    np.minimum.at(ymin, comp, pts[:, 1])
    np.maximum.at(ymax, comp, pts[:, 1])
    np.minimum.at(zmin, comp, pts[:, 2])
    np.maximum.at(zmax, comp, pts[:, 2])
    np.add.at(isum, comp, intensity[above])

    span = zmax - zmin
    fx = xmax - xmin
    fy = ymax - ymin
    footprint = np.maximum(fx * fy, 1e-3)
    aspect = np.maximum(fx, fy) / np.maximum(np.minimum(fx, fy), 0.05)
    density = count / footprint
    mean_i = isum / np.maximum(count, 1)

    cls = np.full(m, int(Label.UNKNOWN), dtype=np.uint8)
    cls[(span > 1.2) & (density < 20) & (mean_i < 0.45)] = int(Label.VEGETATION)
    cls[(footprint >= 1.2) & (footprint < 30.0) & (span > 0.7) & (span < 2.6) & (density > 25)] = int(
        Label.VEHICLE
    )
    cls[(span > 0.8) & (span < 2.2) & (footprint < 1.2) & (count < 80)] = int(Label.PEDESTRIAN)
    cls[(span > 0.3) & (span <= 2.5) & (footprint > 0.8) & (aspect > 3.0)] = int(Label.WALL)
    cls[(span > 2.0) & (footprint < 1.5)] = int(Label.POLE)
    cls[(span > 3.0) & (footprint > 3.0)] = int(Label.BUILDING)
    cls[(cls == int(Label.UNKNOWN)) & (span > 2.0)] = int(Label.BUILDING)
    labels[above] = cls[comp]
    return labels


__all__ = ["segment_classical"]
