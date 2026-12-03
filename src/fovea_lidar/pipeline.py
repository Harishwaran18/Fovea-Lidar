"""End-to-end foveated mapping pipeline: scan -> semantics -> 2.5D foveated map."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import AppConfig
from .geometry import voxel_subsample_indices
from .grid.elevation import ElevationMap, MapSnapshot
from .metrics import LatencyProfiler, memory_report, segmentation_report
from .model.segmenter import Segmenter, make_segmenter
from .types import Scan


@dataclass
class FrameResult:
    """Everything produced for one sweep."""

    frame: int
    labels: np.ndarray
    probs: np.ndarray | None
    snapshot: MapSnapshot
    timings: dict[str, float]
    stats: dict[str, Any]
    scan_summary: dict[str, Any] = field(default_factory=dict)
    xyz: np.ndarray | None = None
    gt_labels: np.ndarray | None = None

    @property
    def n_points(self) -> int:
        return int(len(self.labels))

    def as_dict(self, include_stats: bool = True) -> dict[str, Any]:
        out = {
            "frame": self.frame,
            "points": self.n_points,
            "timings": self.timings,
            "scan": self.scan_summary,
        }
        if include_stats:
            out["stats"] = self.stats
        return out

    def evaluate(self, gt_labels: np.ndarray | None = None, xyz: np.ndarray | None = None) -> dict[str, Any]:
        target = self.gt_labels if gt_labels is None else gt_labels
        if target is None:
            raise ValueError("no ground-truth labels available for this frame")
        points = self.xyz if xyz is None else xyz
        return segmentation_report(self.labels, target, xyz=points)


class FoveaPipeline:
    """Owns the segmenter, the foveated map and the latency accounting."""

    def __init__(
        self,
        config: AppConfig | None = None,
        segmenter: Segmenter | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.segmenter = segmenter or make_segmenter(self.config.model)
        self.map = ElevationMap(
            self.config.foveation, self.config.map, num_classes=self.config.model.num_classes
        )
        self.profiler = profiler or LatencyProfiler()
        self.frame = 0
        self.last_result: FrameResult | None = None
        self._max_range = float(self.config.effective_max_range)

    # ------------------------------------------------------------------ config
    def set_segmenter(self, segmenter: Segmenter) -> None:
        self.segmenter = segmenter

    def reset(self) -> None:
        self.map.reset()
        self.frame = 0
        self.profiler.reset()
        self.last_result = None

    # ----------------------------------------------------------------- process
    def process(self, scan: Scan) -> FrameResult:
        t_start = time.perf_counter()
        cfg = self.config
        # the segmenter always sees sensor-frame points: that is what it is trained on
        sensor = scan.points
        cloud = scan.in_map_frame() if cfg.pipeline.use_ego_motion else sensor
        same_frame = cloud is sensor

        with self.profiler.stage("preprocess"):
            sensor_xy = scan.pose[:2, 3] if cfg.pipeline.use_ego_motion else np.zeros(2)
            r = np.sqrt((cloud.xyz[:, 0] - sensor_xy[0]) ** 2 + (cloud.xyz[:, 1] - sensor_xy[1]) ** 2)
            keep = r <= self._max_range
            if not keep.all():
                cloud = cloud.masked(keep)
                sensor = cloud if same_frame else sensor.masked(keep)
            if len(cloud) > cfg.pipeline.max_points:
                idx, _ = voxel_subsample_indices(cloud.xyz, cfg.pipeline.max_points)
                cloud = cloud.take(idx)
                sensor = sensor.take(idx)
            if cfg.pipeline.use_ego_motion:
                self.map.recenter(scan.pose[:2, 3])

        with self.profiler.stage("segmentation"):
            labels = self.segmenter.predict(sensor)
            probs = None
            if cfg.pipeline.keep_probabilities:
                probs = getattr(self.segmenter, "predict_proba", lambda _: None)(sensor)

        with self.profiler.stage("mapping"):
            snapshot = self.map.update(cloud, labels, timestamp=scan.timestamp)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self.profiler.frame(total_ms)
        self.frame += 1

        stats = dict(snapshot.stats)
        stats["fps"] = 1000.0 / max(total_ms, 1e-6)
        stats["frame_ms"] = total_ms
        stats["segmentation_ms"] = self.profiler.samples["segmentation"][-1]
        stats["mapping_ms"] = self.profiler.samples["mapping"][-1]
        stats["preprocess_ms"] = self.profiler.samples["preprocess"][-1]
        stats["points"] = int(len(cloud))
        stats["memory"] = memory_report(snapshot.stats, total_ms)
        stats["segmenter"] = type(self.segmenter).__name__
        stats["ego_local"] = [
            float(scan.pose[0, 3] - snapshot.origin[0]),
            float(scan.pose[1, 3] - snapshot.origin[1]),
        ]
        stats["recentered"] = bool(self.map.last_timings.get("recentered", 0.0))
        stats["labels"] = (
            np.bincount(labels, minlength=self.config.model.num_classes).astype(int).tolist()
            if len(labels)
            else [0] * self.config.model.num_classes
        )

        result = FrameResult(
            frame=self.frame,
            labels=labels,
            probs=probs,
            snapshot=snapshot,
            timings={k: vals[-1] for k, vals in self.profiler.samples.items() if vals},
            stats=stats,
            xyz=cloud.xyz,
            gt_labels=cloud.labels,
            scan_summary={
                "source": scan.source,
                "timestamp": scan.timestamp,
                "pose_xy": [float(scan.pose[0, 3]), float(scan.pose[1, 3])],
                "n_points": int(scan.n),
                "map_origin": list(snapshot.origin),
            },
        )
        self.last_result = result
        return result

    # ------------------------------------------------------------------ report
    def summary(self) -> dict[str, Any]:
        return {
            "frames": self.frame,
            "segmenter": type(self.segmenter).__name__,
            "foveation": self.map.fov.to_dict(),
            "latency": self.profiler.summary(),
            "map": self.map.stats(),
            "memory": memory_report(self.map.stats()),
        }


__all__ = ["FoveaPipeline", "FrameResult"]
