"""Evaluation utilities: segmentation quality, latency, memory and map error."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from .labels import NAMES, NUM_CLASSES, Label


class ConfusionMatrix:
    """Row-major confusion matrix: rows = ground truth, columns = prediction."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        self.num_classes = int(num_classes)
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> None:
        pred = np.asarray(pred, dtype=np.int64).reshape(-1)
        target = np.asarray(target, dtype=np.int64).reshape(-1)
        valid = (target >= 0) & (target < self.num_classes) & (pred >= 0) & (pred < self.num_classes)
        if mask is not None:
            valid &= np.asarray(mask, dtype=bool).reshape(-1)
        if not valid.any():
            return
        flat = target[valid] * self.num_classes + pred[valid]
        self.matrix += np.bincount(flat, minlength=self.num_classes**2).reshape(
            self.num_classes, self.num_classes
        )

    @property
    def support(self) -> np.ndarray:
        return self.matrix.sum(axis=1)

    @property
    def predicted(self) -> np.ndarray:
        return self.matrix.sum(axis=0)

    def iou(self, ignore: tuple[int, ...] = (int(Label.UNKNOWN),)) -> np.ndarray:
        tp = np.diag(self.matrix).astype(np.float64)
        union = self.support + self.predicted - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
        for idx in ignore:
            iou[idx] = np.nan
        return iou

    def miou(self, ignore: tuple[int, ...] = (int(Label.UNKNOWN),)) -> float:
        iou = self.iou(ignore)
        valid = ~np.isnan(iou)
        return float(np.nanmean(iou[valid])) if valid.any() else 0.0

    def accuracy(self) -> float:
        total = self.matrix.sum()
        return float(np.trace(self.matrix) / total) if total else 0.0

    def precision_recall(self) -> tuple[np.ndarray, np.ndarray]:
        tp = np.diag(self.matrix).astype(np.float64)
        precision = np.divide(tp, self.predicted, out=np.zeros_like(tp), where=self.predicted > 0)
        recall = np.divide(tp, self.support, out=np.zeros_like(tp), where=self.support > 0)
        return precision, recall

    def per_class(self) -> list[dict[str, Any]]:
        iou = self.iou()
        precision, recall = self.precision_recall()
        rows = []
        for idx in range(self.num_classes):
            rows.append(
                {
                    "class": idx,
                    "name": NAMES[idx] if idx < len(NAMES) else str(idx),
                    "support": int(self.support[idx]),
                    "predicted": int(self.predicted[idx]),
                    "iou": None if np.isnan(iou[idx]) else float(iou[idx]),
                    "precision": float(precision[idx]),
                    "recall": float(recall[idx]),
                }
            )
        return rows

    def summary(self) -> dict[str, Any]:
        precision, recall = self.precision_recall()
        macro_p = (
            float(np.nanmean(np.where(self.predicted > 0, precision, np.nan)))
            if self.predicted.any()
            else 0.0
        )
        macro_r = float(np.nanmean(np.where(self.support > 0, recall, np.nan))) if self.support.any() else 0.0
        f1 = 2 * macro_p * macro_r / (macro_p + macro_r) if (macro_p + macro_r) > 0 else 0.0
        return {
            "accuracy": self.accuracy(),
            "miou": self.miou(),
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": f1,
            "classes": self.per_class(),
            "matrix": self.matrix.tolist(),
        }


DEFAULT_BANDS: tuple[float, ...] = (0.0, 10.0, 20.0, 30.0, 50.0, 100.0)


def distance_band_report(
    pred: np.ndarray,
    target: np.ndarray,
    xyz: np.ndarray,
    bands: tuple[float, ...] = DEFAULT_BANDS,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Accuracy and mIoU per radial range band (the point of foveation)."""
    r = np.sqrt(np.asarray(xyz)[:, 0] ** 2 + np.asarray(xyz)[:, 1] ** 2)
    out: dict[str, Any] = {"bands": []}
    for lo, hi in zip(bands, bands[1:], strict=False):
        mask = (r >= lo) & (r < hi)
        if not mask.any():
            continue
        cm = ConfusionMatrix(num_classes)
        cm.update(pred[mask], target[mask])
        out["bands"].append(
            {
                "range_m": [lo, hi],
                "points": int(mask.sum()),
                "accuracy": cm.accuracy(),
                "miou": cm.miou(),
            }
        )
    return out


def segmentation_report(
    pred: np.ndarray,
    target: np.ndarray,
    xyz: np.ndarray | None = None,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    cm = ConfusionMatrix(num_classes)
    cm.update(pred, target)
    report = cm.summary()
    if xyz is not None and len(xyz):
        report["by_distance"] = distance_band_report(pred, target, xyz, num_classes=num_classes)
    report["dynamic_iou"] = _dynamic_iou(pred, target)
    return report


def _dynamic_iou(pred: np.ndarray, target: np.ndarray) -> float:
    dyn = np.isin(target, [int(Label.VEHICLE), int(Label.PEDESTRIAN)])
    pred_dyn = np.isin(pred, [int(Label.VEHICLE), int(Label.PEDESTRIAN)])
    inter = np.logical_and(dyn, pred_dyn).sum()
    union = np.logical_or(dyn, pred_dyn).sum()
    return float(inter) / float(union) if union else 0.0


class LatencyProfiler:
    """Collects per-stage timings and computes FPS / percentiles."""

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)
        self.frames: list[float] = []
        self._t0: float | None = None

    def record(self, stage: str, ms: float) -> None:
        self.samples[stage].append(float(ms))

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1000.0)

    def frame(self, ms: float) -> None:
        self.frames.append(float(ms))

    def reset(self) -> None:
        self.samples.clear()
        self.frames.clear()

    def summary(self) -> dict[str, Any]:
        def stats(values: list[float]) -> dict[str, float]:
            arr = np.asarray(values, dtype=np.float64)
            return {
                "mean_ms": float(arr.mean()),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "max_ms": float(np.max(arr)),
                "n": int(arr.size),
            }

        out: dict[str, Any] = {name: stats(vals) for name, vals in self.samples.items() if vals}
        if self.frames:
            frames = np.asarray(self.frames, dtype=np.float64)
            out["total"] = {
                "mean_ms": float(frames.mean()),
                "p50_ms": float(np.percentile(frames, 50)),
                "p95_ms": float(np.percentile(frames, 95)),
                "max_ms": float(np.max(frames)),
                "fps_mean": 1000.0 / max(float(frames.mean()), 1e-9),
                "fps_p95": 1000.0 / max(float(np.percentile(frames, 95)), 1e-9),
                "n": int(frames.size),
            }
        return out

    def as_table(self) -> list[dict[str, Any]]:
        summary = self.summary()
        rows = []
        for name, values in summary.items():
            rows.append({"stage": name, **values})
        return rows


def memory_report(stats: dict[str, Any], frame_ms: float | None = None) -> dict[str, Any]:
    """Turn raw map stats into an explicit memory / compression report."""
    mem = float(stats.get("memory_bytes", 0.0))
    uniform = float(stats.get("uniform_bytes", 0.0))
    voxel = float(stats.get("voxel3d_bytes", 0.0))
    return {
        "map_bytes": mem,
        "map_kib": mem / 1024.0,
        "cells": int(stats.get("n_cells", 0)),
        "mean_cell_size_m": float(stats.get("mean_cell_size_m", 0.0)),
        "uniform_5cm_bytes": uniform,
        "voxel3d_5cm_bytes": voxel,
        "savings_vs_uniform": (1.0 - mem / uniform) if uniform else 0.0,
        "savings_vs_voxel3d": (1.0 - mem / voxel) if voxel else 0.0,
        "compression_vs_uniform": (uniform / mem) if mem else 0.0,
        "compression_vs_voxel3d": (voxel / mem) if mem else 0.0,
        "bandwidth_kib_s": (mem / 1024.0) * (1000.0 / frame_ms) if frame_ms else 0.0,
    }


def compare_with_ground_truth(
    snapshot: Any,
    gt_height: np.ndarray,
    gt_label: np.ndarray,
    cell: float,
    origin: float,
    height_tolerance: float = 0.5,
) -> dict[str, Any]:
    """Map-level evaluation against the simulator's own 2.5D field."""
    origin_xy = getattr(snapshot, "origin", (0.0, 0.0)) or (0.0, 0.0)
    cx = np.asarray(snapshot["cx"], dtype=np.float64) + float(origin_xy[0])
    cy = np.asarray(snapshot["cy"], dtype=np.float64) + float(origin_xy[1])
    if cx.size == 0:
        return {"cells": 0, "height_mae": 0.0, "height_rmse": 0.0, "label_accuracy": 0.0, "obstacle_iou": 0.0}
    n = gt_height.shape[0]
    ix = np.clip(((cx - origin) / cell).astype(np.int64), 0, n - 1)
    iy = np.clip(((cy - origin) / cell).astype(np.int64), 0, n - 1)
    truth = gt_height[iy, ix].astype(np.float64)
    tlabel = gt_label[iy, ix].astype(np.int64)
    height = np.asarray(snapshot["height"], dtype=np.float64)
    pred_label = np.asarray(snapshot["dominant"], dtype=np.int64)

    obstacle_true = truth > 0.30
    obstacle_pred = height > 0.30
    inter = np.logical_and(obstacle_true, obstacle_pred).sum()
    union = np.logical_or(obstacle_true, obstacle_pred).sum()

    # elevation accuracy is only meaningful where the surface *is* the terrain
    z_surface = np.asarray(snapshot["z_max"], dtype=np.float64)
    ground = np.isin(tlabel, (int(Label.ROAD), int(Label.SIDEWALK), int(Label.TERRAIN)))
    err = z_surface[ground] - truth[ground]
    return {
        "cells": int(cx.size),
        "ground_cells": int(ground.sum()),
        "height_mae": float(np.abs(err).mean()) if err.size else 0.0,
        "height_rmse": float(np.sqrt((err**2).mean())) if err.size else 0.0,
        "height_within_tolerance": float((np.abs(err) <= height_tolerance).mean()) if err.size else 0.0,
        "label_accuracy": float((pred_label == tlabel).mean()),
        "obstacle_iou": float(inter) / float(union) if union else 0.0,
    }


__all__ = [
    "ConfusionMatrix",
    "DEFAULT_BANDS",
    "LatencyProfiler",
    "compare_with_ground_truth",
    "distance_band_report",
    "memory_report",
    "segmentation_report",
]
