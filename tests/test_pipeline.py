from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import AppConfig
from fovea_lidar.pipeline import FoveaPipeline
from fovea_lidar.sim.sources import SyntheticSource


@pytest.fixture(scope="module")
def pipeline():
    cfg = AppConfig().replace(
        **{"source.beams": 16, "source.azimuth_bins": 256, "pipeline.max_points": 40000}
    )
    return FoveaPipeline(cfg), SyntheticSource(cfg.source)


def test_end_to_end_frames(pipeline):
    pipe, source = pipeline
    for _ in range(4):
        result = pipe.process(source.next())
        assert result.labels.shape == (result.n_points,)
        assert result.labels.dtype == np.uint8
        assert result.labels.max() < 10
        snap = result.snapshot
        assert snap.n_cells > 100
        for key in ("fps", "frame_ms", "segmentation_ms", "mapping_ms", "memory", "cells_per_level"):
            assert key in result.stats
        assert 0 < result.stats["fps"] < 500
        assert result.stats["memory"]["compression_vs_uniform"] > 1.5
    assert pipe.frame == 4


def test_deterministic_with_same_seed(pipeline):
    _, source = pipeline
    cfg = AppConfig().replace(**{"source.beams": 16, "source.azimuth_bins": 128, "source.seed": 99})
    a = FoveaPipeline(cfg)
    b = FoveaPipeline(cfg)
    scans_a = SyntheticSource(cfg.source)
    scans_b = SyntheticSource(cfg.source)
    for _ in range(2):
        ra = a.process(scans_a.next())
        rb = b.process(scans_b.next())
        assert np.array_equal(ra.labels, rb.labels)
        assert np.array_equal(ra.snapshot["keys"], rb.snapshot["keys"])
        assert np.allclose(ra.snapshot["height"], rb.snapshot["height"])


def test_ground_truth_evaluation(pipeline):
    pipe, source = pipeline
    result = pipe.process(source.next())
    report = result.evaluate()
    assert 0.4 < report["accuracy"] <= 1.0
    assert len(report["by_distance"]["bands"]) >= 2
    assert 0.0 <= report["dynamic_iou"] <= 1.0


def test_reset(pipeline):
    pipe, source = pipeline
    before = pipe.frame
    pipe.process(source.next())
    assert pipe.frame == before + 1
    pipe.reset()
    assert pipe.frame == 0 and pipe.map.snapshot().n_cells == 0


def test_empty_cloud_is_safe(pipeline):
    pipe, _ = pipeline
    from fovea_lidar.types import PointCloud, Scan

    result = pipe.process(Scan(points=PointCloud(np.zeros((0, 3), np.float32))))
    assert result.n_points == 0
    assert result.snapshot.n_cells >= 0


def test_segmenter_sees_sensor_frame_points():
    """The map works in world coordinates, the network does not: a translation of
    the ego pose must not change what the segmenter is given."""
    from fovea_lidar.types import Scan

    cfg = AppConfig().replace(**{"source.beams": 16, "source.azimuth_bins": 128})
    pipe = FoveaPipeline(cfg)
    source = SyntheticSource(cfg.source)
    scan = source.next()

    seen: list[np.ndarray] = []

    class Recorder:
        name = "recorder"

        def predict(self, cloud):
            seen.append(np.asarray(cloud.xyz, dtype=np.float64).copy())
            return np.ones(len(cloud), dtype=np.uint8)

    pipe.set_segmenter(Recorder())
    pose = np.eye(4)
    pose[:3, 3] = (137.0, -64.0, 0.4)
    shifted = Scan(points=scan.points, pose=pose, timestamp=scan.timestamp)
    pipe.process(shifted)

    assert len(seen) == 1
    np.testing.assert_allclose(seen[0], scan.points.xyz, atol=1e-6)
