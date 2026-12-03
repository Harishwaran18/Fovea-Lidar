"""Compact, append-only replay format for recorded sweeps.

Layout (single ``.npz``)::

    points     (M, 4)  float32  x, y, z, intensity
    labels     (M,)    uint8
    offsets    (F+1,)  int64    frame i spans points[offsets[i]:offsets[i+1]]
    poses      (F, 4, 4) float64
    timestamps (F,)    float64
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..types import PointCloud, Scan


class ReplayWriter:
    def __init__(self) -> None:
        self._points: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._poses: list[np.ndarray] = []
        self._timestamps: list[float] = []

    def append(self, scan: Scan) -> None:
        self._points.append(scan.points.as_array().astype(np.float32))
        labels = scan.points.labels
        self._labels.append(
            np.zeros(len(scan.points), np.uint8) if labels is None else labels.astype(np.uint8)
        )
        self._poses.append(np.asarray(scan.pose, dtype=np.float64))
        self._timestamps.append(float(scan.timestamp))

    def __len__(self) -> int:
        return len(self._points)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        counts = np.array([len(p) for p in self._points], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        points = np.concatenate(self._points) if self._points else np.zeros((0, 4), np.float32)
        labels = np.concatenate(self._labels) if self._labels else np.zeros(0, np.uint8)
        poses = np.stack(self._poses) if self._poses else np.zeros((0, 4, 4))
        stamps = np.asarray(self._timestamps, dtype=np.float64)
        np.savez_compressed(
            path, points=points, labels=labels, offsets=offsets, poses=poses, timestamps=stamps
        )
        return path


class ReplayReader:
    def __init__(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.points = data["points"]
            self.labels = data["labels"]
            self.offsets = data["offsets"]
            self.poses = data["poses"]
            self.timestamps = data["timestamps"]
        self.n_frames = int(len(self.offsets) - 1)
        self._index = 0

    def __len__(self) -> int:
        return self.n_frames

    def next(self) -> Scan | None:
        if self._index >= self.n_frames:
            return None
        i = self._index
        self._index += 1
        lo, hi = int(self.offsets[i]), int(self.offsets[i + 1])
        block = self.points[lo:hi]
        cloud = PointCloud(block[:, :3], intensity=block[:, 3], labels=self.labels[lo:hi])
        return Scan(points=cloud, timestamp=float(self.timestamps[i]), pose=self.poses[i], source="replay")

    def reset(self) -> None:
        self._index = 0


__all__ = ["ReplayReader", "ReplayWriter"]
