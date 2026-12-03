"""Point cloud / scan containers shared by sources, models and the mapper."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import identity_pose, transform_points


@dataclass
class PointCloud:
    """A single LiDAR sweep.

    ``xyz`` is ``(N, 3)`` in metres; ``intensity`` is optional ``(N,)``;
    ``labels`` holds ground-truth semantics when available and ``dynamic`` marks
    points that belong to moving objects (simulator ground truth).
    """

    xyz: np.ndarray
    intensity: np.ndarray | None = None
    labels: np.ndarray | None = None
    dynamic: np.ndarray | None = None
    point_times: np.ndarray | None = None

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must be (N, 3), got {xyz.shape}")
        self.xyz = np.ascontiguousarray(xyz)
        n = len(xyz)
        if self.intensity is not None:
            intensity = np.asarray(self.intensity, dtype=np.float32).reshape(-1)
            if len(intensity) != n:
                raise ValueError(f"intensity length {len(intensity)} != {n}")
            self.intensity = np.ascontiguousarray(intensity)
        if self.labels is not None:
            labels = np.asarray(self.labels, dtype=np.uint8).reshape(-1)
            if len(labels) != n:
                raise ValueError(f"labels length {len(labels)} != {n}")
            self.labels = np.ascontiguousarray(labels)
        if self.dynamic is not None:
            dynamic = np.asarray(self.dynamic, dtype=bool).reshape(-1)
            if len(dynamic) != n:
                raise ValueError(f"dynamic length {len(dynamic)} != {n}")
            self.dynamic = np.ascontiguousarray(dynamic)
        if self.point_times is not None:
            times = np.asarray(self.point_times, dtype=np.float64).reshape(-1)
            if len(times) != n:
                raise ValueError(f"point_times length {len(times)} != {n}")
            self.point_times = np.ascontiguousarray(times)

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def n(self) -> int:
        return len(self)

    @classmethod
    def from_array(cls, array: np.ndarray) -> PointCloud:
        """Build from ``(N, 3)`` xyz or ``(N, 4)`` xyz+intensity."""
        arr = np.asarray(array)
        if arr.ndim != 2 or arr.shape[1] not in (3, 4):
            raise ValueError(f"expected (N, 3|4), got {arr.shape}")
        if arr.shape[1] == 4:
            return cls(xyz=arr[:, :3], intensity=arr[:, 3])
        return cls(xyz=arr)

    def copy(self) -> PointCloud:
        return PointCloud(
            xyz=self.xyz.copy(),
            intensity=None if self.intensity is None else self.intensity.copy(),
            labels=None if self.labels is None else self.labels.copy(),
            dynamic=None if self.dynamic is None else self.dynamic.copy(),
            point_times=None if self.point_times is None else self.point_times.copy(),
        )

    def masked(self, mask: np.ndarray) -> PointCloud:
        mask = np.asarray(mask, dtype=bool)
        return PointCloud(
            xyz=self.xyz[mask],
            intensity=None if self.intensity is None else self.intensity[mask],
            labels=None if self.labels is None else self.labels[mask],
            dynamic=None if self.dynamic is None else self.dynamic[mask],
            point_times=None if self.point_times is None else self.point_times[mask],
        )

    def take(self, index: np.ndarray) -> PointCloud:
        """Gather points by index (order preserved)."""
        index = np.asarray(index)
        return PointCloud(
            xyz=self.xyz[index],
            intensity=None if self.intensity is None else self.intensity[index],
            labels=None if self.labels is None else self.labels[index],
            dynamic=None if self.dynamic is None else self.dynamic[index],
            point_times=None if self.point_times is None else self.point_times[index],
        )

    def within_range(self, max_range: float) -> PointCloud:
        r = np.sqrt(self.xyz[:, 0] ** 2 + self.xyz[:, 1] ** 2)
        return self.masked(r <= max_range)

    def transformed(self, pose: np.ndarray) -> PointCloud:
        out = self.copy()
        out.xyz = transform_points(pose, self.xyz)
        return out

    def features(self, normalize: bool = True) -> np.ndarray:
        """Model input ``(N, 4)``: xyz (optionally scaled) + intensity."""
        xyz = self.xyz.astype(np.float32, copy=True)
        if normalize:
            xyz /= 50.0
        if self.intensity is None:
            intensity = np.zeros((len(self), 1), dtype=np.float32)
        else:
            intensity = self.intensity.reshape(-1, 1)
        return np.ascontiguousarray(np.concatenate([xyz, intensity], axis=1))

    def as_array(self) -> np.ndarray:
        if self.intensity is None:
            return self.xyz
        return np.concatenate([self.xyz, self.intensity.reshape(-1, 1)], axis=1)

    def summary(self) -> dict[str, object]:
        r = np.sqrt(self.xyz[:, 0] ** 2 + self.xyz[:, 1] ** 2) if len(self) else np.zeros(0)
        return {
            "n_points": len(self),
            "range_min": float(np.min(r)) if len(self) else 0.0,
            "range_max": float(np.max(r)) if len(self) else 0.0,
            "z_min": float(np.min(self.xyz[:, 2])) if len(self) else 0.0,
            "z_max": float(np.max(self.xyz[:, 2])) if len(self) else 0.0,
            "has_labels": self.labels is not None,
        }


@dataclass
class Scan:
    """A sweep plus the sensor pose in the map frame."""

    points: PointCloud
    timestamp: float = 0.0
    pose: np.ndarray = field(default_factory=identity_pose)
    frame_id: str = "lidar"
    source: str = "unknown"

    @property
    def n(self) -> int:
        return len(self.points)

    def in_map_frame(self) -> PointCloud:
        if np.allclose(self.pose, np.eye(4)):
            return self.points
        return self.points.transformed(self.pose)


__all__ = ["PointCloud", "Scan"]
