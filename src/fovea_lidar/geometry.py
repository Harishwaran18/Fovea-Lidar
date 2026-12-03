"""Rigid-body transforms, spatial keys and small numpy helpers.

No third-party dependency beyond numpy: the grid engine must stay importable in
minimal runtime images (e.g. an embedded ROS node).
"""

from __future__ import annotations

import warnings

import numpy as np

# Cell keys pack (level, ix, iy) into one int64 so that a whole frame can be
# grouped with a single ``np.unique`` call.
LEVEL_BITS = 4
XY_BITS = 29
XY_OFFSET = 1 << (XY_BITS - 1)
LEVEL_SHIFT = 2 * XY_BITS
XY_MASK = (1 << XY_BITS) - 1

# 3D voxel hash: 21 bits per axis (+-1_048_575 voxels ~ 52 km at 5 cm).
VOXEL_BITS = 21
VOXEL_OFFSET = 1 << (VOXEL_BITS - 1)
VOXEL_MASK = (1 << VOXEL_BITS) - 1


def identity_pose() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def pose_from_xy_yaw(x: float, y: float, yaw: float, z: float = 0.0) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0], pose[0, 1] = c, -s
    pose[1, 0], pose[1, 1] = s, c
    pose[0, 3], pose[1, 3], pose[2, 3] = x, y, z
    return pose


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to ``(N, 3)`` points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3).astype(np.float32)
    out = pts @ pose[:3, :3].T + pose[:3, 3]
    return out.astype(np.float32, copy=False)


def invert_pose(pose: np.ndarray) -> np.ndarray:
    rot = pose[:3, :3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -rot.T @ pose[:3, 3]
    return inv


def compose_pose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)


def yaw_from_pose(pose: np.ndarray) -> float:
    return float(np.arctan2(pose[1, 0], pose[0, 0]))


def translate_pose(pose: np.ndarray, dx: float, dy: float) -> np.ndarray:
    out = np.array(pose, dtype=np.float64, copy=True)
    out[0, 3] += dx
    out[1, 3] += dy
    return out


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def euclidean_radius(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    return np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)


def chebyshev_radius(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    return np.maximum(np.abs(xy[:, 0]), np.abs(xy[:, 1]))


def pack_cell_keys(level: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    lvl = np.asarray(level, dtype=np.int64)
    x = np.asarray(ix, dtype=np.int64) + XY_OFFSET
    y = np.asarray(iy, dtype=np.int64) + XY_OFFSET
    if np.any(x < 0) or np.any(x > XY_MASK) or np.any(y < 0) or np.any(y > XY_MASK):
        raise ValueError("cell index out of the packable range")
    return (lvl << LEVEL_SHIFT) | (x << XY_BITS) | y


def unpack_cell_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.asarray(keys, dtype=np.int64)
    level = (keys >> LEVEL_SHIFT).astype(np.int8)
    ix = ((keys >> XY_BITS) & XY_MASK).astype(np.int64) - XY_OFFSET
    iy = (keys & XY_MASK).astype(np.int64) - XY_OFFSET
    return level, ix.astype(np.int32), iy.astype(np.int32)


def hash_voxels(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    x = np.asarray(ix, dtype=np.int64) + VOXEL_OFFSET
    y = np.asarray(iy, dtype=np.int64) + VOXEL_OFFSET
    z = np.asarray(iz, dtype=np.int64) + VOXEL_OFFSET
    if np.any(x < 0) or np.any(y < 0) or np.any(z < 0):
        raise ValueError("voxel index out of the packable range")
    return (x << (2 * VOXEL_BITS)) | (y << VOXEL_BITS) | z


def voxelize(xyz: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(unique_keys, inverse_index, counts)`` for a point cloud."""
    xyz = np.asarray(xyz, dtype=np.float64)
    ijk = np.floor(xyz / float(size)).astype(np.int64)
    keys = hash_voxels(ijk[:, 0], ijk[:, 1], ijk[:, 2])
    uniq, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return uniq, inverse.astype(np.int64), counts.astype(np.int64)


def subsample_points(
    xyz: np.ndarray,
    features: np.ndarray,
    max_points: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Deterministic index selection capped at ``max_points``.

    Uses a voxel-grid stride (keeps spatial coverage) and falls back to uniform
    random sampling when the voxel grid still yields too many points.
    """
    n = len(xyz)
    if max_points <= 0 or n <= max_points:
        return np.arange(n)
    _, inverse, counts = voxelize(xyz, size=max(0.05, _guess_voxel_size(n, max_points)))
    keep = np.zeros(len(counts), dtype=bool)
    rng = rng or np.random.default_rng(0)
    # one point per occupied voxel, chosen at random
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(len(counts)))
    jitter = (rng.random(len(counts)) * counts).astype(np.int64)
    first = order[np.clip(starts + jitter, 0, n - 1)]
    if len(first) > max_points:
        first = first[rng.choice(len(first), size=max_points, replace=False)]
    del keep, features
    return np.sort(first)


def _guess_voxel_size(n: int, target: int) -> float:
    # assume the points fill a 200 m x 200 m x 6 m volume
    volume = 200.0 * 200.0 * 6.0
    return float((volume * target / max(n, 1)) ** (1.0 / 3.0))


def _shifted(grid: np.ndarray, dy: int, dx: int, fill: float = np.nan) -> np.ndarray:
    out = np.full_like(grid, fill)
    h, w = grid.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = grid[ys, xs]
    return out


def nan_box_filter(grid: np.ndarray, radius: int) -> np.ndarray:
    """NaN-aware box filter (used to smooth the ground surface)."""
    if radius <= 0:
        return grid.copy()
    acc = np.zeros_like(grid)
    cnt = np.zeros_like(grid)
    valid = np.isfinite(grid)
    filled = np.where(valid, grid, 0.0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            acc += _shifted(filled, dy, dx, 0.0)
            cnt += _shifted(valid.astype(np.float64), dy, dx, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
    return out


def fill_nan_pyramid(grid: np.ndarray) -> np.ndarray:
    """Fill NaNs from coarser pyramid levels (O(N), no scipy needed)."""
    if not np.isnan(grid).any():
        return grid.copy()
    pyramid = [grid]
    while min(pyramid[-1].shape) > 1 and np.isnan(pyramid[-1]).any():
        g = pyramid[-1]
        h, w = (g.shape[0] // 2) * 2, (g.shape[1] // 2) * 2
        block = g[:h, :w].reshape(h // 2, 2, w // 2, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            coarse = np.nanmean(block, axis=(1, 3))
        pyramid.append(coarse)
        if coarse.size <= 4:
            break
    out = pyramid[-1].copy()
    if np.isnan(out).all():
        return np.zeros_like(grid)
    out = np.where(np.isnan(out), np.nanmedian(out), out)
    for fine in reversed(pyramid[:-1]):
        up = np.repeat(np.repeat(out, 2, axis=0), 2, axis=1)[: fine.shape[0], : fine.shape[1]]
        if up.shape != fine.shape:
            pad = [(0, fine.shape[i] - up.shape[i]) for i in range(2)]
            up = np.pad(up, pad, mode="edge")
        out = np.where(np.isfinite(fine), fine, up)
    return out


def bilinear_sample(
    grid: np.ndarray, x: np.ndarray, y: np.ndarray, x0: float, y0: float, res: float
) -> np.ndarray:
    """Bilinearly sample ``grid`` (row-major, origin ``x0, y0``) at metric ``x, y``."""
    fx = (np.asarray(x, dtype=np.float64) - x0) / res
    fy = (np.asarray(y, dtype=np.float64) - y0) / res
    h, w = grid.shape
    fx = np.clip(fx, 0.0, w - 1.001)
    fy = np.clip(fy, 0.0, h - 1.001)
    x0i = np.floor(fx).astype(np.int64)
    y0i = np.floor(fy).astype(np.int64)
    tx = fx - x0i
    ty = fy - y0i
    x1i = np.minimum(x0i + 1, w - 1)
    y1i = np.minimum(y0i + 1, h - 1)
    v00 = grid[y0i, x0i]
    v01 = grid[y0i, x1i]
    v10 = grid[y1i, x0i]
    v11 = grid[y1i, x1i]
    return (v00 * (1 - tx) * (1 - ty) + v01 * tx * (1 - ty) + v10 * (1 - tx) * ty + v11 * tx * ty)


__all__ = [
    "bilinear_sample",
    "chebyshev_radius",
    "compose_pose",
    "euclidean_radius",
    "fill_nan_pyramid",
    "hash_voxels",
    "identity_pose",
    "invert_pose",
    "nan_box_filter",
    "pack_cell_keys",
    "pose_from_xy_yaw",
    "subsample_points",
    "transform_points",
    "translate_pose",
    "unpack_cell_keys",
    "voxelize",
    "wrap_angle",
    "yaw_from_pose",
]


def voxel_subsample_indices(
    xyz: np.ndarray, max_points: int, start: float = 0.10, max_size: float = 2.0
) -> tuple[np.ndarray, float]:
    """One representative point per voxel, coarsening until ``max_points``.

    Returns the selected indices and the voxel size used, so that callers can
    propagate predictions back to the full cloud through the same lattice.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) <= max_points:
        return np.arange(len(xyz)), float(start)
    size = float(start)
    while True:
        ijk = np.floor(xyz / size).astype(np.int64)
        keys = hash_voxels(ijk[:, 0], ijk[:, 1], ijk[:, 2])
        order = np.argsort(keys, kind="stable")
        uniq, starts = np.unique(keys[order], return_index=True)
        idx = order[starts]
        if len(idx) <= max_points:
            return np.sort(idx), size
        if size >= max_size:
            # Very sparse clouds (or a tiny budget): fall back to a uniform
            # random subset so the cap is always honoured.
            rng = np.random.default_rng(0)
            keep = rng.choice(len(idx), size=max_points, replace=False)
            return np.sort(idx[keep]), size
        size *= 1.5


__all__.append("voxel_subsample_indices")
