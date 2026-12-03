"""End-to-end foveated mapping pipeline: scan -> semantics -> 2.5D foveated map."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import AppConfig
from .geometry import voxel_subsample_indices
from .grid.elevation import ElevationMap, MapSnapshot
from .metrics import LatencyProfiler, memory_report, segmentation_report
from .model.segmenter import ClassicalSegmenter, Segmenter, make_segmenter
from .runtime.pose import PoseProvider, deskew_cloud, pose_map_lidar
from .runtime.validation import InvalidScanError, validate_scan
from .types import PointCloud, Scan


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
        pose_provider: PoseProvider | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.segmenter_error: str | None = None
        self.segmenter_probe_ms: float | None = None
        if segmenter is not None:
            self.segmenter = segmenter
        else:
            try:
                self.segmenter = make_segmenter(self.config.model)
            except Exception as exc:  # noqa: BLE001 - a bad checkpoint must not stop the map
                if not self.config.pipeline.fallback_to_classical:
                    raise
                self.segmenter_error = f"{type(exc).__name__}: {exc}"
                self.segmenter = ClassicalSegmenter()
        if self.config.pipeline.probe_segmenter and not isinstance(self.segmenter, ClassicalSegmenter):
            self._probe_segmenter()
        map_cfg = dataclasses.replace(
            self.config.map, time_based_decay=self.config.pipeline.time_based_decay
        )
        self.map = ElevationMap(
            self.config.foveation, map_cfg, num_classes=self.config.model.num_classes
        )
        self.profiler = profiler or LatencyProfiler()
        self.pose_provider = pose_provider
        self.frame = 0
        self.last_result: FrameResult | None = None
        self.rejected_scans = 0
        self.deskewed_points = 0
        self.last_reject_reason: str | None = None
        self._last_timestamp: float | None = None
        self._max_range = float(self.config.effective_max_range)

    def _probe_segmenter(self) -> None:
        """Measure one forward pass; fall back when it cannot meet the budget."""
        rng = np.random.default_rng(0)
        points = rng.uniform(-30.0, 30.0, (4096, 3)).astype(np.float32)
        cloud = PointCloud(points, intensity=rng.random(4096).astype(np.float32))
        started = time.perf_counter()
        try:
            self.segmenter.predict(cloud)
        except Exception as exc:  # noqa: BLE001
            if not self.config.pipeline.fallback_to_classical:
                raise
            self.segmenter_error = f"probe: {type(exc).__name__}: {exc}"
            self.segmenter = ClassicalSegmenter()
            return
        self.segmenter_probe_ms = (time.perf_counter() - started) * 1000.0
        budget = float(self.config.pipeline.max_latency_ms)
        if self.segmenter_probe_ms > budget and self.config.pipeline.fallback_to_classical:
            self.segmenter_error = (
                f"probe: {type(self.segmenter).__name__} took {self.segmenter_probe_ms:.1f} ms "
                f"> {budget:.1f} ms budget"
            )
            self.segmenter = ClassicalSegmenter()

    # ------------------------------------------------------------------ config
    def set_segmenter(self, segmenter: Segmenter) -> None:
        self.segmenter = segmenter

    def set_pose_provider(self, provider: PoseProvider | None) -> None:
        self.pose_provider = provider

    def reset(self) -> None:
        self.map.reset()
        self.frame = 0
        self.profiler.reset()
        self.last_result = None
        self.rejected_scans = 0
        self.deskewed_points = 0
        self.last_reject_reason = None
        self._last_timestamp = None

    # ----------------------------------------------------------------- process
    def process(self, scan: Scan) -> FrameResult:
        t_start = time.perf_counter()
        cfg = self.config
        if cfg.pipeline.validate_scans:
            reason = validate_scan(scan, cfg.pipeline, cfg.source, self._last_timestamp)
            if reason is not None:
                self.rejected_scans += 1
                self.last_reject_reason = reason
                raise InvalidScanError(reason)
        if scan.timestamp > 0.0:
            self._last_timestamp = float(scan.timestamp)

        sensor = scan.points
        extrinsic = cfg.extrinsic
        if cfg.pipeline.use_ego_motion:
            if cfg.pipeline.deskew and sensor.point_times is not None and self.pose_provider is not None:
                map_xyz = deskew_cloud(
                    sensor, scan.timestamp, self.pose_provider, extrinsic, fallback_pose=scan.pose
                )
                cloud = PointCloud(
                    map_xyz,
                    intensity=sensor.intensity,
                    labels=sensor.labels,
                    dynamic=sensor.dynamic,
                    point_times=sensor.point_times,
                )
                self.deskewed_points += len(sensor)
            else:
                cloud = sensor.transformed(pose_map_lidar(scan.pose, extrinsic))
        else:
            cloud = sensor

        with self.profiler.stage("preprocess"):
            sensor_xy = scan.pose[:2, 3] if cfg.pipeline.use_ego_motion else np.zeros(2)
            r = np.sqrt((cloud.xyz[:, 0] - sensor_xy[0]) ** 2 + (cloud.xyz[:, 1] - sensor_xy[1]) ** 2)
            keep = r <= self._max_range
            if not keep.all():
                cloud = cloud.masked(keep)
                sensor = sensor.masked(keep)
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
        stats["segmenter_error"] = self.segmenter_error
        stats["segmenter_probe_ms"] = self.segmenter_probe_ms
        stats["ego_local"] = [
            float(scan.pose[0, 3] - snapshot.origin[0]),
            float(scan.pose[1, 3] - snapshot.origin[1]),
        ]
        stats["recentered"] = bool(self.map.last_timings.get("recentered", 0.0))
        stats["rejected_scans"] = int(self.rejected_scans)
        stats["deskewed_points"] = int(self.deskewed_points)
        stats["timestamp"] = float(scan.timestamp)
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
            "rejected_scans": int(self.rejected_scans),
            "deskewed_points": int(self.deskewed_points),
            "last_reject_reason": self.last_reject_reason,
        }


__all__ = ["FoveaPipeline", "FrameResult"]
