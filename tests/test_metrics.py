from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.metrics import (
    ConfusionMatrix,
    LatencyProfiler,
    compare_with_ground_truth,
    distance_band_report,
    memory_report,
    segmentation_report,
)


def test_confusion_matrix_math():
    cm = ConfusionMatrix(3)
    cm.update(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]))
    assert cm.accuracy() == pytest.approx(0.75)
    iou = cm.iou(ignore=())
    assert iou[0] == pytest.approx(1.0)
    assert iou[1] == pytest.approx(1 / 2)  # tp=1, one false positive
    assert iou[2] == pytest.approx(1 / 2)  # tp=1, one false negative
    assert cm.miou(ignore=(0,)) == pytest.approx(0.5)


def test_confusion_matrix_ignores_invalid_labels():
    cm = ConfusionMatrix(3)
    cm.update(np.array([0, 1]), np.array([0, 255]))
    assert cm.matrix.sum() == 1


def test_perfect_prediction_scores_one():
    labels = np.array([0, 1, 2, 1, 2, 0])
    cm = ConfusionMatrix(3)
    cm.update(labels, labels)
    assert cm.miou(ignore=()) == pytest.approx(1.0)
    assert cm.accuracy() == pytest.approx(1.0)


def test_distance_bands_split_by_radius():
    pred = np.array([1, 1, 1, 1])
    target = np.array([1, 1, 2, 2])
    xyz = np.array([[1, 0, 0], [15, 0, 0], [25, 0, 0], [60, 0, 0]], dtype=float)
    report = distance_band_report(pred, target, xyz)
    bands = {tuple(b["range_m"]): b for b in report["bands"]}
    assert bands[(0.0, 10.0)]["accuracy"] == 1.0
    assert bands[(10.0, 20.0)]["accuracy"] == 1.0
    assert bands[(20.0, 30.0)]["accuracy"] == 0.0


def test_segmentation_report_dynamic_iou():
    pred = np.array([8, 8, 1, 1])
    target = np.array([8, 1, 1, 9])
    report = segmentation_report(pred, target)
    assert 0.0 < report["dynamic_iou"] < 1.0
    assert "matrix" in report


def test_latency_profiler_percentiles():
    prof = LatencyProfiler()
    for value in (10, 20, 30, 40):
        prof.record("stage", value)
        prof.frame(value)
    summary = prof.summary()
    assert summary["stage"]["mean_ms"] == pytest.approx(25.0)
    assert summary["stage"]["p95_ms"] >= 30
    assert summary["total"]["fps_mean"] == pytest.approx(1000 / 25.0)
    assert len(prof.as_table()) == 2


def test_memory_report_ratios():
    stats = {
        "memory_bytes": 1_000_000,
        "uniform_bytes": 10_000_000,
        "voxel3d_bytes": 1_000_000_000,
        "n_cells": 10_000,
        "mean_cell_size_m": 0.2,
    }
    report = memory_report(stats, frame_ms=20.0)
    assert report["compression_vs_uniform"] == pytest.approx(10.0)
    assert report["savings_vs_voxel3d"] > 0.99
    assert report["bandwidth_kib_s"] > 0


def test_compare_with_ground_truth_perfect_match():
    class Snap(dict):
        origin = (0.0, 0.0)

    h = np.zeros((10, 10), np.float32)
    h[5, 5] = 2.0
    label = np.zeros((10, 10), np.uint8)
    label[5, 5] = 4
    label[0, 0] = 1
    snap = Snap()
    snap.update(
        cx=np.array([5.0, 0.5]),
        cy=np.array([5.0, 0.5]),
        height=np.array([2.0, 0.0]),
        z_max=np.array([2.0, 0.0], np.float32),
        dominant=np.array([4, 1], np.uint8),
        size=np.array([0.05, 0.05]),
        level=np.array([0, 0], np.int8),
        n_points=np.array([1, 1], np.uint16),
    )
    report = compare_with_ground_truth(snap, h, label, cell=1.0, origin=0.0)
    assert report["height_mae"] == pytest.approx(0.0, abs=1e-6)
    assert report["ground_cells"] == 1  # only the drivable cell is scored for elevation
    assert report["label_accuracy"] == 1.0
    assert report["obstacle_iou"] == 1.0
