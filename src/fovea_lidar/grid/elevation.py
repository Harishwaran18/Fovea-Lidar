"""Temporal, sparse, multi-layer 2.5D elevation map.

The map stores one record per *occupied* leaf cell of the foveated grid:

* geometry: level, indices, cell size, centre, Chebyshev distance
* surface statistics: point count, ``z_min`` / ``z_max`` / ``z_mean``, intensity
* a normalised semantic distribution (temporally filtered) plus derived
  ``dominant`` / ``confidence`` / ``dynamic`` / ``traversable`` layers
* bookkeeping: observations, last seen frame

Everything is a flat numpy array kept sorted by cell key, so a frame is
processed with a handful of vectorised ``sort``/``reduceat``/``bincount`` calls.
Memory is therefore proportional to the *occupied* foveated cells, not to a
dense uniform volume.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import FoveationConfig, MapConfig
from ..geometry import (
    bilinear_sample,
    chebyshev_radius,
    fill_nan_pyramid,
    nan_box_filter,
    transform_points,
)
from ..labels import DYNAMIC, IGNORE_INDEX, NUM_CLASSES, Label
from ..types import PointCloud
from .foveation import FoveationLevels

_DYNAMIC_IDS = np.array([int(lbl) for lbl in DYNAMIC], dtype=np.intp)


@dataclass
class MapSnapshot:
    """Read-only view of the map at one frame (arrays are not copied)."""

    frame_index: int
    arrays: dict[str, np.ndarray]
    stats: dict[str, Any] = field(default_factory=dict)
    origin: tuple[float, float] = (0.0, 0.0)
    timestamp: float = 0.0
    ground: np.ndarray | None = None
    ground_res: float = 1.0

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    def __getattr__(self, name: str) -> Any:
        arrays = self.__dict__.get("arrays", {})
        if name in arrays:
            return arrays[name]
        raise AttributeError(f"MapSnapshot has no field {name!r}")

    def __len__(self) -> int:
        return int(len(self.arrays.get("keys", ())))

    @property
    def n_cells(self) -> int:
        return len(self)

    @property
    def nbytes(self) -> int:
        return int(sum(arr.nbytes for arr in self.arrays.values()))

    def centres(self) -> np.ndarray:
        return np.stack([self.arrays["cx"], self.arrays["cy"]], axis=1)

    def as_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "origin": list(self.origin),
            "n_cells": self.n_cells,
            "nbytes": self.nbytes,
            "stats": self.stats,
            "ground_res": self.ground_res,
        }
        if include_arrays:
            out["arrays"] = {k: v.tolist() for k, v in self.arrays.items()}
        return out

    def save(self, path: str) -> None:
        arrays: dict[str, np.ndarray] = dict(self.arrays)
        arrays["frame_index"] = np.asarray(self.frame_index)
        arrays["origin"] = np.asarray(self.origin)
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]

    def payload_arrays(self) -> dict[str, np.ndarray]:
        """Compact consumer schema (no debug/statistics arrays)."""
        names = (
            "keys",
            "cx",
            "cy",
            "size",
            "ground_z",
            "height",
            "dominant",
            "confidence",
            "traversable",
        )
        out = {name: self.arrays[name] for name in names if name in self.arrays}
        out["origin"] = np.asarray(self.origin, dtype=np.float64)
        out["timestamp"] = np.asarray(self.timestamp, dtype=np.float64)
        out["frame_index"] = np.asarray(self.frame_index, dtype=np.int64)
        return out

    def to_payload(self, format: str = "npz") -> bytes:
        """Serialise the map for another process/ECU.

        ``npz`` is zero-dependency on the producer side; ``msgpack`` needs the
        optional ``msgpack`` package and stores dtype/shape metadata so a
        non-Python consumer can rebuild the arrays.
        """
        arrays = self.payload_arrays()
        if format == "npz":
            import io

            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)  # type: ignore[arg-type]
            return buffer.getvalue()
        if format == "msgpack":
            try:
                import msgpack
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ImportError("msgpack output needs the [msgpack] extra") from exc
            packed = {
                "schema": "fovea-lidar/map/v1",
                "arrays": {
                    name: {
                        "dtype": arr.dtype.str,
                        "shape": list(arr.shape),
                        "data": arr.tobytes(),
                    }
                    for name, arr in arrays.items()
                },
            }
            return msgpack.packb(packed, use_bin_type=True)
        raise ValueError(f"unknown payload format {format!r}")

    @classmethod
    def from_payload(cls, payload: bytes, format: str = "npz") -> MapSnapshot:
        """Inverse of :meth:`to_payload` (useful for tests and consumers)."""
        if format == "npz":
            import io

            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
        elif format == "msgpack":
            try:
                import msgpack
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ImportError("msgpack payloads need the [msgpack] extra") from exc
            packed = msgpack.unpackb(payload, raw=False)
            arrays = {
                name: np.frombuffer(meta["data"], dtype=np.dtype(meta["dtype"])).reshape(meta["shape"])
                for name, meta in packed["arrays"].items()
            }
        else:
            raise ValueError(f"unknown payload format {format!r}")
        frame_index = int(arrays.pop("frame_index", np.asarray(0)))
        timestamp = float(arrays.pop("timestamp", np.asarray(0.0)))
        origin_values = arrays.pop("origin", np.asarray([0.0, 0.0]))
        origin = (float(origin_values[0]), float(origin_values[1]))
        return cls(frame_index=frame_index, arrays=arrays, origin=origin, timestamp=timestamp)

    @classmethod
    def load(cls, path: str) -> MapSnapshot:
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files if k not in {"frame_index", "origin"}}
            frame_index = int(data["frame_index"]) if "frame_index" in data.files else 0
            origin = (
                (float(data["origin"][0]), float(data["origin"][1]))
                if "origin" in data.files
                else (0.0, 0.0)
            )
        return cls(frame_index=frame_index, arrays=arrays, origin=origin)


class ElevationMap:
    """Sparse foveated 2.5D semantic elevation map."""

    def __init__(
        self,
        foveation: FoveationLevels | FoveationConfig | None = None,
        config: MapConfig | None = None,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        if foveation is None:
            foveation = FoveationLevels()
        elif isinstance(foveation, FoveationConfig):
            foveation = FoveationLevels(foveation)
        self.fov = foveation
        self.cfg = config or MapConfig()
        self.num_classes = num_classes
        self.origin = np.zeros(2, dtype=np.float64)
        self.frame_index = -1
        self.timestamp = 0.0
        self._has_timestamp = False
        self._dt: float | None = None
        self.points_ingested = 0
        self.cells_pruned = 0
        self.state = self._empty_state(0)
        self._ground: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._ground_ready = False
        self._init_ground_grid()
        self.last_timings: dict[str, float] = {}

    def _init_ground_grid(self) -> None:
        res = float(self.cfg.ground_resolution)
        extent = float(self.fov.max_range)
        n = int(np.ceil(2.0 * extent / res)) + 1
        self._ground = np.full((n, n), np.nan, dtype=np.float32)
        self._ground_ready = False

    def _empty_state(self, n: int) -> dict[str, np.ndarray]:
        k = self.num_classes

        def zeros(dtype: Any, fill: float = 0.0) -> np.ndarray:
            return np.full(n, fill, dtype=dtype)

        return {
            "keys": np.zeros(n, dtype=np.int64),
            "level": zeros(np.int8),
            "ix": zeros(np.int32),
            "iy": zeros(np.int32),
            "size": zeros(np.float32),
            "cx": zeros(np.float32),
            "cy": zeros(np.float32),
            "distance": zeros(np.float32),
            "n_points": zeros(np.uint16),
            "n_obs": zeros(np.uint16),
            "last_seen": zeros(np.int32, -1),
            "z_min": zeros(np.float32, np.inf),
            "z_max": zeros(np.float32, -np.inf),
            "z_mean": zeros(np.float32),
            "intensity": zeros(np.float32),
            "ground_z": zeros(np.float32),
            "height": zeros(np.float32),
            "class_score": np.zeros((n, k), dtype=np.float32),
            "dominant": zeros(np.uint8),
            "confidence": zeros(np.float32),
            "dynamic": zeros(np.float32),
            "slope": zeros(np.float32),
            "traversable": zeros(bool),
        }

    def reset(self) -> None:
        self.state = self._empty_state(0)
        self.origin[:] = 0.0
        self.frame_index = -1
        self.timestamp = 0.0
        self._has_timestamp = False
        self._dt = None
        self.points_ingested = 0
        self.cells_pruned = 0
        self._init_ground_grid()

    def update(
        self,
        cloud: PointCloud,
        labels: np.ndarray | None = None,
        pose: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> MapSnapshot:
        """Fuse one sweep (already in map frame unless ``pose`` is given)."""
        t0 = time.perf_counter()
        self.frame_index += 1
        self._dt = None
        if timestamp is not None:
            stamp = float(timestamp)
            if self._has_timestamp:
                dt = stamp - self.timestamp
                # Clamp implausible jumps (clock resets, pauses) back to the
                # per-frame fallback rather than freezing or exploding decay.
                if 0.0 < dt <= max(1.0, 10.0 * self.cfg.reference_dt):
                    self._dt = dt
            self.timestamp = stamp
            self._has_timestamp = True
        cfg = self.cfg

        xyz = cloud.xyz
        if pose is not None and not np.allclose(pose, np.eye(4)):
            xyz = transform_points(pose, xyz)
        xyz = np.asarray(xyz, dtype=np.float64)
        n = len(xyz)
        if labels is None:
            labels = cloud.labels
        lab = np.zeros(n, dtype=np.uint8) if labels is None else np.asarray(labels, dtype=np.uint8).reshape(-1)
        inten = np.zeros(n, dtype=np.float32) if cloud.intensity is None else cloud.intensity

        local = xyz[:, :2] - self.origin
        radius = np.maximum(np.abs(local[:, 0]), np.abs(local[:, 1]))
        keep = (
            np.isfinite(xyz).all(axis=1)
            & (radius <= self.fov.max_range)
            & (xyz[:, 2] >= cfg.min_height)
            & (xyz[:, 2] <= cfg.max_height)
            & (lab != IGNORE_INDEX)
        )
        n_kept = int(keep.sum())
        self.points_ingested += n_kept

        if n_kept:
            obs = self._aggregate(local[keep], xyz[keep, 2], lab[keep], inten[keep])
            self._merge(obs)
            self._prune()
            self._estimate_ground()
            self._derive()
        t1 = time.perf_counter()
        self.last_timings = {"fusion_ms": (t1 - t0) * 1000.0, "points": float(n_kept)}
        return self.snapshot()

    def _aggregate(
        self, local_xy: np.ndarray, z: np.ndarray, labels: np.ndarray, intensity: np.ndarray
    ) -> dict[str, np.ndarray]:
        assign = self.fov.assign(local_xy)
        keys = assign.keys
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        uniq, starts = np.unique(sorted_keys, return_index=True)
        counts = np.diff(np.append(starts, len(sorted_keys))).astype(np.int64)

        zs = z[order]
        ints = intensity[order]
        labs = labels[order]
        n_cells = len(uniq)

        gid = np.repeat(np.arange(n_cells, dtype=np.int64), counts)
        flat = gid * self.num_classes + labs.astype(np.int64)
        class_counts = np.bincount(flat, minlength=n_cells * self.num_classes).reshape(n_cells, self.num_classes)
        row = class_counts.sum(axis=1, keepdims=True)
        class_score = np.divide(class_counts, np.maximum(row, 1), dtype=np.float32)

        level = assign.level[order][starts]
        center = assign.center[order][starts]
        return {
            "keys": uniq,
            "level": level,
            "ix": assign.ix[order][starts],
            "iy": assign.iy[order][starts],
            "size": assign.size[order][starts],
            "cx": center[:, 0],
            "cy": center[:, 1],
            "distance": assign.distance[order][starts],
            "n_points": counts.astype(np.uint16),
            "z_min": np.minimum.reduceat(zs, starts),
            "z_max": np.maximum.reduceat(zs, starts),
            "z_mean": (np.add.reduceat(zs, starts) / counts).astype(np.float32),
            "intensity": (np.add.reduceat(ints, starts) / counts).astype(np.float32),
            "class_score": class_score,
        }

    def _effective_alpha(self, alpha_per_frame: float) -> float:
        """Rescale a per-frame EMA constant to the observed time step."""
        dt = self._dt
        if dt is None or not self.cfg.time_based_decay:
            return float(alpha_per_frame)
        ratio = dt / float(self.cfg.reference_dt)
        return float(1.0 - (1.0 - float(alpha_per_frame)) ** ratio)

    def _dynamic_decay_factor(self) -> float:
        cfg = self.cfg
        dt = self._dt
        if dt is None or not cfg.time_based_decay:
            return float(cfg.dynamic_decay)
        if cfg.dynamic_decay_per_s is not None:
            return float(cfg.dynamic_decay_per_s**dt)
        return float(cfg.dynamic_decay ** (dt / cfg.reference_dt))

    def _max_age_frames(self) -> int:
        cfg = self.cfg
        dt = self._dt
        if dt is None or not cfg.time_based_decay or cfg.max_cell_age_s is None:
            return int(cfg.max_cell_age)
        return max(1, int(round(cfg.max_cell_age_s / dt)))

    def _merge(self, obs: dict[str, np.ndarray]) -> None:
        cfg = self.cfg
        old = self.state
        old_keys = old["keys"]
        new_keys = obs["keys"]
        frame = self.frame_index

        if len(old_keys) == 0:
            st = self._empty_state(len(new_keys))
            for name in ("keys", "level", "ix", "iy", "size", "cx", "cy", "distance"):
                st[name][:] = obs[name]
            for name in ("n_points", "z_min", "z_max", "z_mean", "intensity", "class_score"):
                st[name] = obs[name]
            st["n_obs"][:] = 1
            st["last_seen"][:] = frame
            st["ground_z"] = obs["z_min"]
            st["height"] = np.maximum(0.0, obs["z_max"] - obs["z_min"])
            self.state = st
            return

        if len(old_keys) == len(new_keys) and np.array_equal(old_keys, new_keys):
            self._update_in_place(obs)
            return

        # Merge two sorted key arrays without a full sort: only the (small)
        # set of new cells is inserted, everything else keeps its position.
        pos = np.searchsorted(old_keys, new_keys)
        pos_clip = np.clip(pos, 0, len(old_keys) - 1)
        exists = old_keys[pos_clip] == new_keys
        ins_pos = pos[~exists]
        if ins_pos.size:
            merged = np.insert(old_keys, ins_pos, new_keys[~exists])
        else:
            merged = old_keys.copy()
        pos_old = np.searchsorted(merged, old_keys)
        pos_new = np.empty(len(new_keys), dtype=np.int64)
        pos_new[exists] = pos_old[pos[exists]]
        pos_new[~exists] = ins_pos + np.arange(ins_pos.size)

        st = self._empty_state(len(merged))
        st["keys"][:] = merged
        defaults = self._empty_state(1)
        for name in old:
            if name == "keys":
                continue
            if not ins_pos.size:
                st[name] = old[name].copy()
                continue
            if name in obs:
                new_vals = obs[name][~exists]
            else:
                shape = (ins_pos.size,) + old[name].shape[1:]
                new_vals = np.broadcast_to(defaults[name], shape).copy()
            st[name] = np.insert(old[name], ins_pos, new_vals, axis=0)

        for name in ("level", "ix", "iy", "size", "cx", "cy", "distance"):
            st[name][pos_new] = obs[name]

        idx_ex = pos_new[exists]
        idx_new = pos_new[~exists]

        if len(idx_new):
            for name in ("n_points", "z_min", "z_max", "z_mean", "intensity", "class_score"):
                st[name][idx_new] = obs[name][~exists]
            st["n_obs"][idx_new] = 1
            st["ground_z"][idx_new] = obs["z_min"][~exists]
            st["height"][idx_new] = np.maximum(0.0, obs["z_max"][~exists] - obs["z_min"][~exists])

        if len(idx_ex):
            a = self._effective_alpha(cfg.height_ema)
            c = self._effective_alpha(cfg.class_ema)
            st["n_points"][idx_ex] = obs["n_points"][exists]
            st["n_obs"][idx_ex] = np.minimum(st["n_obs"][idx_ex].astype(np.int32) + 1, 65535).astype(np.uint16)
            st["z_min"][idx_ex] = (1 - a) * st["z_min"][idx_ex] + a * obs["z_min"][exists]
            st["z_max"][idx_ex] = (1 - a) * st["z_max"][idx_ex] + a * obs["z_max"][exists]
            st["z_mean"][idx_ex] = (1 - a) * st["z_mean"][idx_ex] + a * obs["z_mean"][exists]
            st["intensity"][idx_ex] = (1 - a) * st["intensity"][idx_ex] + a * obs["intensity"][exists]
            st["class_score"][idx_ex] = (1 - c) * st["class_score"][idx_ex] + c * obs["class_score"][exists]

        st["last_seen"][pos_new] = frame
        self.state = st

        # Fade dynamic evidence where nothing was observed this frame so parked
        # cars / pedestrians do not linger forever.
        stale = np.ones(len(merged), dtype=bool)
        stale[pos_new] = False
        rows = np.flatnonzero(stale)
        decay = self._dynamic_decay_factor()
        if len(rows) and decay < 1.0:
            self.state["class_score"][np.ix_(rows, _DYNAMIC_IDS)] *= decay

    def _update_in_place(self, obs: dict[str, np.ndarray]) -> None:
        st = self.state
        a = self._effective_alpha(self.cfg.height_ema)
        c = self._effective_alpha(self.cfg.class_ema)
        st["n_points"] = obs["n_points"]
        st["z_min"] = (1 - a) * st["z_min"] + a * obs["z_min"]
        st["z_max"] = (1 - a) * st["z_max"] + a * obs["z_max"]
        st["z_mean"] = (1 - a) * st["z_mean"] + a * obs["z_mean"]
        st["intensity"] = (1 - a) * st["intensity"] + a * obs["intensity"]
        st["class_score"] = (1 - c) * st["class_score"] + c * obs["class_score"]
        st["n_obs"] = np.minimum(st["n_obs"].astype(np.int32) + 1, 65535).astype(np.uint16)
        st["last_seen"][:] = self.frame_index

    @staticmethod
    def _isin_sorted(queries: np.ndarray, sorted_values: np.ndarray) -> np.ndarray:
        if len(sorted_values) == 0:
            return np.zeros(len(queries), dtype=bool)
        idx = np.clip(np.searchsorted(sorted_values, queries), 0, len(sorted_values) - 1)
        return sorted_values[idx] == queries

    def _prune(self) -> None:
        st = self.state
        if len(st["keys"]) == 0:
            return
        keep = (self.frame_index - st["last_seen"]) <= self._max_age_frames()
        removed = int((~keep).sum())
        if removed:
            self.cells_pruned += removed
            self.state = {k: v[keep] for k, v in st.items()}

    def _estimate_ground(self) -> None:
        st = self.state
        n = len(st["keys"])
        if n == 0:
            return
        cfg = self.cfg
        res = float(cfg.ground_resolution)
        extent = float(self.fov.max_range)
        n_blocks = self._ground.shape[0]
        x0 = -extent

        bx = np.clip(np.floor((st["cx"] - x0) / res).astype(np.int64), 0, n_blocks - 1)
        by = np.clip(np.floor((st["cy"] - x0) / res).astype(np.int64), 0, n_blocks - 1)
        bid = by * n_blocks + bx
        nb = n_blocks * n_blocks
        z_min = st["z_min"].astype(np.float64)

        order = np.argsort(bid, kind="stable")
        bid_sorted = bid[order]
        starts = np.searchsorted(bid_sorted, np.arange(nb))
        block_min = np.full(nb, np.inf, dtype=np.float64)
        valid = starts < len(bid_sorted)
        if valid.any():
            block_min[valid] = np.minimum.reduceat(z_min[order], starts[valid])

        # Average the near-minimum cells of each block: robust to noisy returns
        # while still following curbs and slopes.
        tolerance = max(0.30, 2.0 * float(cfg.obstacle_height))
        cand = z_min <= block_min[bid] + tolerance
        sums = np.bincount(bid, weights=np.where(cand, z_min, 0.0), minlength=nb)
        cnts = np.bincount(bid, weights=cand.astype(np.float64), minlength=nb)
        seeds = np.where(cnts > 0, sums / np.maximum(cnts, 1.0), np.nan).reshape(n_blocks, n_blocks)

        seeds = nan_box_filter(seeds, int(cfg.ground_smoothing))
        seeds = fill_nan_pyramid(seeds)

        if self._ground_ready and self._ground.shape == seeds.shape:
            alpha = self._effective_alpha(cfg.ground_ema)
            blended = np.where(
                np.isfinite(self._ground) & np.isfinite(seeds),
                (1 - alpha) * self._ground + alpha * seeds,
                seeds,
            ).astype(np.float32)
        else:
            blended = seeds
        self._ground = np.array(blended, dtype=np.float32)
        self._ground_ready = True

        sampled = bilinear_sample(self._ground, st["cx"], st["cy"], x0, x0, res)
        st["ground_z"][:] = np.asarray(sampled, dtype=np.float32).reshape(-1)
        st["height"] = np.maximum(0.0, st["z_max"] - st["ground_z"]).astype(np.float32)

        gy, gx = np.gradient(self._ground.astype(np.float64), res)
        slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
        st["slope"] = bilinear_sample(slope, st["cx"], st["cy"], x0, x0, res).astype(np.float32)

    def _derive(self) -> None:
        st = self.state
        if len(st["keys"]) == 0:
            return
        cs = st["class_score"]
        row = cs.sum(axis=1)
        nz = row > 0
        cs[nz] /= row[nz, None]
        cs[~nz] = 0.0
        st["dominant"] = np.where(nz, cs.argmax(axis=1), 0).astype(np.uint8)
        st["confidence"] = np.where(nz, cs.max(axis=1), 0.0).astype(np.float32)
        st["dynamic"] = cs[:, _DYNAMIC_IDS].sum(axis=1).astype(np.float32)

        drivable = st["dominant"] == int(Label.ROAD)
        flat = st["height"] <= float(self.cfg.obstacle_height)
        gentle = st["slope"] <= float(self.cfg.max_slope_deg)
        st["traversable"] = (drivable & flat & gentle).astype(bool)

    # ------------------------------------------------------------------- views
    def snapshot(self) -> MapSnapshot:
        return MapSnapshot(
            frame_index=self.frame_index,
            arrays=dict(self.state),
            stats=self.stats(),
            origin=(float(self.origin[0]), float(self.origin[1])),
            timestamp=self.timestamp,
            ground=self._ground if self._ground_ready else None,
            ground_res=float(self.cfg.ground_resolution),
        )

    def stats(self) -> dict[str, Any]:
        st = self.state
        n = len(st["keys"])
        cells_per_level = np.bincount(st["level"].astype(np.int64), minlength=self.fov.n_levels).tolist()
        max_range = float(self.fov.max_range)
        bytes_per_cell = 16
        uniform_cells = int(round((2 * max_range / self.fov.finest) ** 2))
        z_span = float(self.cfg.max_height - self.cfg.min_height)
        voxel_cells = int(round(uniform_cells * (z_span / self.fov.finest)))
        memory = self.memory_bytes()
        return {
            "frame_index": self.frame_index,
            "n_cells": n,
            "cells_per_level": cells_per_level,
            "mean_cell_size_m": float(st["size"].mean()) if n else 0.0,
            "points": int(st["n_points"].sum()) if n else 0,
            "memory_bytes": memory,
            "dense_foveated_cells": self.fov.dense_cell_count(),
            "dense_foveated_bytes": self.fov.dense_cell_count() * bytes_per_cell,
            "uniform_cells": uniform_cells,
            "uniform_bytes": uniform_cells * bytes_per_cell,
            "voxel3d_cells": voxel_cells,
            "voxel3d_bytes": voxel_cells * bytes_per_cell,
            "compression_vs_uniform": (uniform_cells * bytes_per_cell / memory) if memory else 0.0,
            "compression_vs_voxel3d": (voxel_cells * bytes_per_cell / memory) if memory else 0.0,
            "drivable_cells": int(st["traversable"].sum()),
            "obstacle_cells": int((st["height"] > float(self.cfg.obstacle_height)).sum()),
            "dynamic_cells": int((st["dynamic"] > 0.5).sum()),
            "mean_confidence": float(st["confidence"].mean()) if n else 0.0,
            "cells_pruned": int(self.cells_pruned),
            "points_ingested": int(self.points_ingested),
            "origin": [float(self.origin[0]), float(self.origin[1])],
            "fusion_ms": float(self.last_timings.get("fusion_ms", 0.0)),
            "dt_s": float(self._dt) if self._dt is not None else None,
            "timestamp": float(self.timestamp),
        }

    def memory_bytes(self) -> int:
        return int(sum(arr.nbytes for arr in self.state.values()) + self._ground.nbytes)

    # --------------------------------------------------------------- re-foveate
    def recenter(self, center_xy: np.ndarray | tuple[float, float]) -> bool:
        """Re-foveate the map around a new sensor position.

        Cells live in sensor-local coordinates, so when the ego moves far enough
        the map is re-bucketed into the new foveation schedule: fine cells
        behind the vehicle merge into coarser ones. Memory stays bounded on long
        drives while coverage is preserved.

        The threshold is a distance in metres (``map.recenter_distance``), not a
        fraction of the range, so the 5 cm zone really follows the vehicle.
        """
        target = np.asarray(center_xy, dtype=np.float64).reshape(2)
        if np.max(np.abs(target - self.origin)) < float(self.cfg.recenter_distance):
            return False
        st = self.state
        if len(st["keys"]) == 0:
            self.origin = target
            self._init_ground_grid()
            return True

        world = np.stack([st["cx"] + self.origin[0], st["cy"] + self.origin[1]], axis=1)
        local = world - target
        in_roi = chebyshev_radius(local) <= self.fov.max_range
        st = {k: v[in_roi] for k, v in st.items()}
        local = local[in_roi]
        if len(local) == 0:
            self.state = self._empty_state(0)
            self.origin = target
            self._init_ground_grid()
            return True

        assign = self.fov.assign(local)
        uniq, first, inv = np.unique(assign.keys, return_index=True, return_inverse=True)
        m = len(uniq)
        w = st["n_points"].astype(np.float64) + 1.0

        def weighted_mean(values: np.ndarray) -> np.ndarray:
            num = np.bincount(inv, weights=values.astype(np.float64) * w, minlength=m)
            den = np.bincount(inv, weights=w, minlength=m)
            return (num / np.maximum(den, 1e-9)).astype(np.float32)

        cs = st["class_score"].astype(np.float64)
        cs_sum = np.stack(
            [np.bincount(inv, weights=cs[:, k] * w, minlength=m) for k in range(self.num_classes)], axis=1
        )
        cs_mean = np.divide(cs_sum, np.maximum(cs_sum.sum(axis=1, keepdims=True), 1e-9), dtype=np.float32)

        z_min = np.full(m, np.inf, dtype=np.float64)
        z_max = np.full(m, -np.inf, dtype=np.float64)
        np.minimum.at(z_min, inv, st["z_min"].astype(np.float64))
        np.maximum.at(z_max, inv, st["z_max"].astype(np.float64))
        n_obs = np.zeros(m, dtype=np.uint16)
        np.maximum.at(n_obs, inv, st["n_obs"])

        new = self._empty_state(m)
        new["keys"] = uniq
        new["level"] = assign.level[first].astype(np.int8)
        new["ix"] = assign.ix[first].astype(np.int32)
        new["iy"] = assign.iy[first].astype(np.int32)
        new["size"] = assign.size[first].astype(np.float32)
        new["cx"] = assign.center[first, 0].astype(np.float32)
        new["cy"] = assign.center[first, 1].astype(np.float32)
        new["distance"] = assign.distance[first].astype(np.float32)
        new["n_points"] = np.minimum(
            np.bincount(inv, weights=st["n_points"].astype(np.float64), minlength=m), 65535
        ).astype(np.uint16)
        new["n_obs"] = n_obs
        new["last_seen"] = np.full(m, self.frame_index, dtype=np.int32)
        new["z_min"] = z_min.astype(np.float32)
        new["z_max"] = z_max.astype(np.float32)
        new["z_mean"] = weighted_mean(st["z_mean"])
        new["intensity"] = weighted_mean(st["intensity"])
        new["ground_z"] = weighted_mean(st["ground_z"])
        new["height"] = np.maximum(0.0, new["z_max"] - new["ground_z"]).astype(np.float32)
        new["class_score"] = cs_mean
        new["slope"] = weighted_mean(st["slope"])
        self.state = new
        self.origin = target
        self._init_ground_grid()
        self._derive()
        return True

    def level_of(self, xy: np.ndarray) -> np.ndarray:
        """Cell size (metres) that a point at ``xy`` maps to."""
        return self.fov.assign(np.asarray(xy, dtype=np.float64) - self.origin).size

    # ----------------------------------------------------------------- exports
    def to_npz(self, path: str) -> None:
        self.snapshot().save(path)

    def as_dense(self, resolution: float | None = None, fill: float = np.nan) -> tuple[np.ndarray, float]:
        """Rasterise the height layer into a dense array (debug / export)."""
        st = self.state
        res = float(resolution or self.fov.finest)
        extent = float(self.fov.max_range)
        n = int(np.ceil(2 * extent / res)) + 1
        img = np.full((n, n), fill, dtype=np.float32)
        if len(st["keys"]) == 0:
            return img, res
        bx = np.clip(np.floor((st["cx"] + extent) / res).astype(np.int64), 0, n - 1)
        by = np.clip(np.floor((st["cy"] + extent) / res).astype(np.int64), 0, n - 1)
        img[by, bx] = st["height"]
        return img, res


__all__ = ["ElevationMap", "MapSnapshot"]
