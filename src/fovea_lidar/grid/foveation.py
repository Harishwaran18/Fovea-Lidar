"""Radial level-of-detail (foveation) schedule.

Why a nested schedule?
----------------------
A naive "clip cells at the ring boundary" projection creates slivers, double
counts and gaps. Instead we require every cell size to be an integer multiple of
the previous one, so the levels are *nested*: one coarse cell is exactly tiled by
``ratio**2`` finer cells. The union of the selected cells then tiles the plane
exactly, with no overlap and no hole, and a point can be assigned to its unique
leaf cell in O(levels) arithmetic -- no tree traversal, no leaf enumeration.

Definition
----------
For a point ``p`` and level ``l`` with cell size ``s_l``, let ``C_l(p)`` be the
``s_l`` cell that contains ``p`` and ``d(C)`` the Chebyshev distance from the
origin to ``C`` (the natural metric for square cells). Level ``l`` is used when

    d(C_l(p)) >= r_{l-1}        (r_{-1} := 0)

i.e. when the *whole* cell lies beyond the inner radius of ring ``l``. Because
``C_{l}(p)`` contains ``C_{l-1}(p)``, the qualifying levels form a prefix and the
leaf is ``max{l : d(C_l(p)) >= r_{l-1}}`` -- exactly one cell per point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import FoveationConfig
from ..geometry import chebyshev_radius, pack_cell_keys


@dataclass(frozen=True)
class FoveationLevel:
    level: int
    cell_size: float
    inner_radius: float
    outer_radius: float
    ratio_to_previous: int = 1

    @property
    def area(self) -> float:
        return (2.0 * self.outer_radius) ** 2 - (2.0 * self.inner_radius) ** 2

    @property
    def dense_cells(self) -> int:
        return int(round(self.area / (self.cell_size**2)))

    def to_dict(self) -> dict[str, float | int]:
        return {
            "level": self.level,
            "cell_size_m": self.cell_size,
            "inner_radius_m": self.inner_radius,
            "outer_radius_m": self.outer_radius,
            "ratio_to_previous": self.ratio_to_previous,
            "dense_cells": self.dense_cells,
        }


@dataclass(frozen=True)
class CellAssignment:
    """Vectorised point -> leaf-cell assignment."""

    keys: np.ndarray
    level: np.ndarray
    ix: np.ndarray
    iy: np.ndarray
    size: np.ndarray
    center: np.ndarray
    distance: np.ndarray

    def __len__(self) -> int:
        return int(len(self.keys))

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "keys": self.keys,
            "level": self.level,
            "ix": self.ix,
            "iy": self.iy,
            "size": self.size,
            "center": self.center,
            "distance": self.distance,
        }


class FoveationLevels:
    """Immutable, validated foveation schedule with vectorised assignment."""

    def __init__(
        self,
        config: FoveationConfig | None = None,
        cell_sizes: tuple[float, ...] | None = None,
        radii: tuple[float, ...] | None = None,
    ) -> None:
        if config is None:
            config = FoveationConfig(
                cell_sizes=cell_sizes or FoveationConfig().cell_sizes,
                radii=radii or FoveationConfig().radii,
            )
        self.config = config
        self.cell_sizes = np.asarray(config.cell_sizes, dtype=np.float64)
        self.radii = np.asarray(config.radii, dtype=np.float64)
        self.n_levels = len(self.cell_sizes)
        ratios = [1]
        for fine, coarse in zip(self.cell_sizes, self.cell_sizes[1:], strict=False):
            ratios.append(int(round(coarse / fine)))
        self.ratios = tuple(ratios)
        self.levels = tuple(
            FoveationLevel(
                level=i,
                cell_size=float(self.cell_sizes[i]),
                inner_radius=float(self.radii[i - 1]) if i > 0 else 0.0,
                outer_radius=float(self.radii[i]),
                ratio_to_previous=ratios[i],
            )
            for i in range(self.n_levels)
        )

    # ------------------------------------------------------------------ basic
    @property
    def max_range(self) -> float:
        return float(self.radii[-1])

    @property
    def finest(self) -> float:
        return float(self.cell_sizes[0])

    @property
    def coarsest(self) -> float:
        return float(self.cell_sizes[-1])

    def cell_size(self, level: int) -> float:
        return float(self.cell_sizes[level])

    def __len__(self) -> int:
        return self.n_levels

    def __repr__(self) -> str:
        schedule = ", ".join(f"{lv.cell_size:g}m<={lv.outer_radius:g}m" for lv in self.levels)
        return f"FoveationLevels({schedule})"

    # ------------------------------------------------------------- assignment
    def level_for_points(self, xy: np.ndarray) -> np.ndarray:
        """Return the leaf level index for every ``(x, y)`` point."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"xy must be (N, 2), got {xy.shape}")
        level = np.zeros(len(xy), dtype=np.int8)
        if len(xy) == 0:
            return level
        for lvl in range(1, self.n_levels):
            size = self.cell_sizes[lvl]
            # Chebyshev distance from the origin to the level-l cell containing
            # each point (0 when the cell straddles the origin).
            cell_center = np.floor(xy / size) * size + 0.5 * size
            d = np.maximum(0.0, np.abs(cell_center) - 0.5 * size)
            d = np.maximum(d[:, 0], d[:, 1])
            level[d >= self.radii[lvl - 1]] = lvl
        return level

    def assign(self, xy: np.ndarray) -> CellAssignment:
        """Assign points to their unique leaf cell."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"xy must be (N, 2), got {xy.shape}")
        level = self.level_for_points(xy)
        size = self.cell_sizes[level]
        ix = np.floor(xy[:, 0] / size).astype(np.int64)
        iy = np.floor(xy[:, 1] / size).astype(np.int64)
        center = np.stack([(ix + 0.5) * size, (iy + 0.5) * size], axis=1)
        distance = chebyshev_radius(center)
        keys = pack_cell_keys(level, ix, iy)
        return CellAssignment(
            keys=keys,
            level=level.astype(np.int8, copy=False),
            ix=ix.astype(np.int32, copy=False),
            iy=iy.astype(np.int32, copy=False),
            size=size.astype(np.float32, copy=False),
            center=center,
            distance=distance,
        )

    def assign_points(self, xyz: np.ndarray) -> CellAssignment:
        return self.assign(np.asarray(xyz, dtype=np.float64)[:, :2])

    # ------------------------------------------------------------- statistics
    def dense_cell_count(self, max_range: float | None = None) -> int:
        """Number of cells of the ideal (fully materialised) foveated grid."""
        limit = float(max_range if max_range is not None else self.max_range)
        total = 0.0
        inner = 0.0
        for size, radius in zip(self.cell_sizes, self.radii, strict=True):
            outer = min(float(radius), limit)
            if outer <= inner:
                break
            total += ((2.0 * outer) ** 2 - (2.0 * inner) ** 2) / (float(size) ** 2)
            inner = outer
        return int(round(total))

    def mean_cell_size(self) -> float:
        """Area-weighted mean cell size of the foveated footprint."""
        total_area = 0.0
        weighted = 0.0
        inner = 0.0
        for size, outer in zip(self.cell_sizes, self.radii, strict=True):
            area = (2.0 * outer) ** 2 - (2.0 * inner) ** 2
            weighted += area * float(size)
            total_area += area
            inner = float(outer)
        return weighted / total_area if total_area else 0.0

    def describe(self) -> list[dict[str, float | int]]:
        return [lv.to_dict() for lv in self.levels]

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_sizes": self.cell_sizes.tolist(),
            "radii": self.radii.tolist(),
            "max_range": self.max_range,
            "dense_cells": self.dense_cell_count(),
            "mean_cell_size_m": self.mean_cell_size(),
            "levels": self.describe(),
        }


__all__ = ["CellAssignment", "FoveationLevel", "FoveationLevels"]
