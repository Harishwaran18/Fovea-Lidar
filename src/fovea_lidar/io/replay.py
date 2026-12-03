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
from types import SimpleNamespace

import numpy as np

from ..types import PointCloud, Scan


class ReplayWriter:
    def __init__(self) -> None:
        self._points: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._poses: list[np.ndarray] = []
        self._timestamps: list[float] = []
        self._point_times: list[np.ndarray] | None = None

    def append(self, scan: Scan) -> None:
        self._points.append(scan.points.as_array().astype(np.float32))
        labels = scan.points.labels
        self._labels.append(
            np.zeros(len(scan.points), np.uint8) if labels is None else labels.astype(np.uint8)
        )
        self._poses.append(np.asarray(scan.pose, dtype=np.float64))
        self._timestamps.append(float(scan.timestamp))
        if scan.points.point_times is not None:
            if self._point_times is None:
                self._point_times = []
            self._point_times.append(np.asarray(scan.points.point_times, dtype=np.float64))
        elif self._point_times is not None:
            self._point_times.append(np.zeros(len(scan.points), dtype=np.float64))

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
        payload: dict[str, np.ndarray] = {
            "points": points,
            "labels": labels,
            "offsets": offsets,
            "poses": poses,
            "timestamps": stamps,
        }
        if self._point_times is not None:
            payload["point_times"] = np.concatenate(self._point_times)
        np.savez_compressed(path, **payload)  # type: ignore[arg-type]
        return path


class ReplayReader:
    def __init__(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.points = data["points"]
            self.labels = data["labels"]
            self.offsets = data["offsets"]
            self.poses = data["poses"]
            self.timestamps = data["timestamps"]
            self.point_times = data["point_times"] if "point_times" in data.files else None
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
        cloud = PointCloud(
            block[:, :3],
            intensity=block[:, 3],
            labels=self.labels[lo:hi],
            point_times=None if self.point_times is None else self.point_times[lo:hi],
        )
        return Scan(points=cloud, timestamp=float(self.timestamps[i]), pose=self.poses[i], source="replay")

    def reset(self) -> None:
        self._index = 0


class ReplaySource:
    """Replay a recording as fast as the consumer can map it."""

    def __init__(self, path: str | Path, loop: bool = False) -> None:
        self.reader = ReplayReader(path)
        self.loop = loop
        self.path = str(path)
        self.cfg = SimpleNamespace(frames=len(self.reader))

    def next(self) -> Scan | None:
        scan = self.reader.next()
        if scan is None and self.loop:
            self.reader.reset()
            scan = self.reader.next()
        return scan

    def reset(self) -> None:
        self.reader.reset()

    def close(self) -> None:
        return None

    @property
    def metadata(self) -> dict[str, object]:
        return {"kind": "replay", "path": self.path, "frames": len(self.reader), "paced": False}


class PacedReplaySource:
    """Replay a recording at its original timestamps (optionally sped up)."""

    def __init__(self, path: str | Path, speed: float = 1.0, loop: bool = False) -> None:
        self.reader = ReplayReader(path)
        self.speed = float(speed)
        self.loop = loop
        self.path = str(path)
        self.cfg = SimpleNamespace(frames=len(self.reader))
        self._wall_start: float | None = None
        self._stamp_start: float | None = None

    def next(self) -> Scan | None:
        import time

        scan = self.reader.next()
        if scan is None:
            if not self.loop:
                return None
            self.reset()
            scan = self.reader.next()
            if scan is None:
                return None
        if self._wall_start is None:
            self._wall_start = time.monotonic()
            self._stamp_start = scan.timestamp
        target = self._wall_start + (scan.timestamp - (self._stamp_start or 0.0)) / max(self.speed, 1e-6)
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        return scan

    def reset(self) -> None:
        self.reader.reset()
        self._wall_start = None
        self._stamp_start = None

    def close(self) -> None:
        return None

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "kind": "replay",
            "path": self.path,
            "frames": len(self.reader),
            "paced": True,
            "speed": self.speed,
        }


__all__ = ["PacedReplaySource", "ReplayReader", "ReplaySource", "ReplayWriter"]
