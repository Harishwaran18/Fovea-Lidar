"""Datasets for semantic segmentation training.

* :class:`SyntheticSegDataset` streams labelled sweeps from the built-in city.
* :class:`NpzSegDataset` reads a folder of ``.npz`` clouds with ``labels``.

Both return fixed-size batches of ``feats`` ``(N, 4)`` and ``labels`` ``(N,)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import TrainConfig
from ..geometry import voxel_subsample_indices
from ..labels import NUM_CLASSES
from ..sim.synthetic import CityConfig, SyntheticWorld


class _FrameStore:
    """Compact in-memory frame storage with optional on-disk cache."""

    def __init__(self, frames: list[dict[str, np.ndarray]] | None = None) -> None:
        self.frames: list[dict[str, np.ndarray]] = frames or []

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        return self.frames[i]

    @classmethod
    def load(cls, path: str | Path) -> _FrameStore:
        with np.load(path, allow_pickle=False) as data:
            points, labels, offsets = data["points"], data["labels"], data["offsets"]
        frames = []
        for i in range(len(offsets) - 1):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            frames.append({"points": points[lo:hi].copy(), "labels": labels[lo:hi].copy()})
        return cls(frames)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        counts = np.array([len(f["points"]) for f in self.frames], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        points = np.concatenate([f["points"] for f in self.frames]) if self.frames else np.zeros((0, 4))
        labels = np.concatenate([f["labels"] for f in self.frames]) if self.frames else np.zeros(0, np.uint8)
        np.savez_compressed(path, points=points, labels=labels, offsets=offsets)


class SyntheticSegDataset:
    """Labelled sweeps rendered by the ray-cast city simulator."""

    def __init__(
        self,
        cfg: TrainConfig,
        n_frames: int | None = None,
        seed: int | None = None,
        cache_dir: str | Path | None = None,
        world: SyntheticWorld | None = None,
        augment: bool | None = None,
        max_points: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.n_frames = int(n_frames if n_frames is not None else cfg.frames)
        self.seed = int(seed if seed is not None else cfg.seed)
        self.max_points = int(max_points if max_points is not None else cfg.max_points)
        self.augment = bool(cfg.augment if augment is None else augment)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.num_classes = NUM_CLASSES
        self.store = self._load_or_build(world)

    @property
    def frame_count(self) -> int:
        return len(self.store)

    def _load_or_build(self, world: SyntheticWorld | None) -> _FrameStore:
        cache = None
        if self.cache_dir is not None:
            cache = self.cache_dir / f"seg_{self.cfg.scenario}_{self.n_frames}_{self.max_points}_{self.seed}.npz"
            if cache.exists():
                return _FrameStore.load(cache)
        if world is None:
            world = SyntheticWorld(CityConfig(seed=self.seed))
        frames: list[dict[str, np.ndarray]] = []
        for i in range(self.n_frames):
            frame_rng = np.random.default_rng(self.seed * 1_000_003 + i)
            pose = world.sample_pose(frame_rng)
            cloud = world.render(pose, frame_rng)
            if cloud.n == 0:
                continue
            idx, _ = voxel_subsample_indices(cloud.xyz, self.max_points)
            feats = cloud.features(normalize=True)[idx]
            labels = cloud.labels
            assert labels is not None
            frames.append({"points": feats, "labels": labels[idx]})
        store = _FrameStore(frames)
        if cache is not None:
            store.save(cache)
        return store

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, index: int) -> dict[str, Any]:
        frame = self.store[index]
        feats = frame["points"].astype(np.float32, copy=True)
        labels = frame["labels"].astype(np.int64, copy=True)
        rng = np.random.default_rng(self.seed * 7919 + index)

        if self.augment:
            yaw = float(rng.uniform(0.0, 2 * np.pi))
            c, s = np.cos(yaw), np.sin(yaw)
            x, y = feats[:, 0].copy(), feats[:, 1].copy()
            feats[:, 0] = c * x - s * y
            feats[:, 1] = s * x + c * y
            scale = float(rng.uniform(0.95, 1.05))
            feats[:, :3] *= scale
            feats[:, 3] += rng.normal(0.0, 0.02, size=len(feats)).astype(np.float32)
            keep = rng.random(len(feats)) > 0.05
            if keep.sum() > 64:
                feats, labels = feats[keep], labels[keep]

        n = len(feats)
        if n >= self.max_points:
            sel = rng.choice(n, size=self.max_points, replace=False)
        else:
            sel = rng.choice(n, size=self.max_points, replace=True)
        return {
            "feats": np.ascontiguousarray(feats[sel]),
            "labels": np.ascontiguousarray(labels[sel]),
            "xyz": np.ascontiguousarray(feats[sel, :3] * 50.0),
        }


class NpzSegDataset:
    """Folder (or list) of ``.npz`` clouds with an ``xyz`` and a ``labels`` array."""

    def __init__(self, files: list[str | Path], max_points: int = 24576, augment: bool = False) -> None:
        self.files = [Path(f) for f in files]
        self.max_points = int(max_points)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        with np.load(self.files[index]) as data:
            xyz = data["xyz"].astype(np.float32)
            labels = data["labels"].astype(np.int64)
            intensity = data["intensity"].astype(np.float32) if "intensity" in data else None
        feats = np.concatenate(
            [xyz / 50.0, (intensity if intensity is not None else np.zeros(len(xyz), np.float32))[:, None]], 1
        )
        rng = np.random.default_rng(index)
        n = len(feats)
        sel = rng.choice(n, size=self.max_points, replace=n < self.max_points)
        return {
            "feats": np.ascontiguousarray(feats[sel]),
            "labels": np.ascontiguousarray(labels[sel]),
            "xyz": np.ascontiguousarray(xyz[sel]),
        }


__all__ = ["NpzSegDataset", "SyntheticSegDataset"]
