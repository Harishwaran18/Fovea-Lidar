from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import MapConfig
from fovea_lidar.grid.elevation import ElevationMap
from fovea_lidar.labels import Label
from fovea_lidar.types import PointCloud


def _decay_run(hz: int, seconds: float = 2.0, time_based: bool = True) -> float:
    """Vehicle probability after it stops being observed for ``seconds``."""
    elevation = ElevationMap(config=MapConfig(time_based_decay=time_based, max_cell_age=1000))
    dt = 1.0 / hz
    frames = int(seconds * hz)
    mixed = np.array([[5.00, 5.00, 1.0], [5.01, 5.01, 0.0], [20.0, 20.0, 0.0]], np.float32)
    labels = np.array([Label.VEHICLE, Label.ROAD, Label.ROAD], np.uint8)
    elevation.update(PointCloud(mixed, labels=labels), timestamp=0.0)
    for i in range(1, frames):
        ground = np.array([[20.0, 20.0, 0.0]], np.float32)
        elevation.update(PointCloud(ground, labels=np.array([Label.ROAD], np.uint8)), timestamp=i * dt)
    near = np.flatnonzero(np.hypot(elevation.state["cx"] - 5, elevation.state["cy"] - 5) < 0.2)
    assert len(near) == 1
    return float(elevation.state["class_score"][near[0], Label.VEHICLE])


def test_time_based_decay_is_rate_independent():
    slow = _decay_run(10, time_based=True)
    fast = _decay_run(20, time_based=True)
    assert slow == pytest.approx(fast, rel=0.2)
    assert slow < 0.1


def test_frame_based_decay_depends_on_rate():
    slow = _decay_run(10, time_based=False)
    fast = _decay_run(20, time_based=False)
    assert fast < slow / 5.0


def test_max_cell_age_seconds_scales_with_rate():
    def prune_count(hz: int) -> int:
        elevation = ElevationMap(
            config=MapConfig(time_based_decay=True, max_cell_age=1000, max_cell_age_s=0.3)
        )
        dt = 1.0 / hz
        elevation.update(
            PointCloud(
                np.array([[5, 5, 1.0], [20, 20, 0.0]], np.float32),
                labels=np.array([Label.VEHICLE, Label.ROAD], np.uint8),
            ),
            timestamp=0.0,
        )
        for i in range(1, int(1.0 * hz)):
            elevation.update(
                PointCloud(np.array([[20, 20, 0.0]], np.float32), labels=np.array([Label.ROAD], np.uint8)),
                timestamp=i * dt,
            )
        return elevation.stats()["cells_pruned"]

    assert prune_count(10) >= 1
    assert prune_count(20) >= 1
    assert abs(prune_count(10) - prune_count(20)) <= 1


def test_map_payload_roundtrip():
    elevation = ElevationMap()
    cloud = PointCloud(
        np.array([[1, 1, 0], [2, 2, 1]], np.float32),
        labels=np.array([Label.ROAD, Label.BUILDING], np.uint8),
    )
    snapshot = elevation.update(cloud, cloud.labels, timestamp=1.5)
    for fmt in ("npz", "msgpack"):
        if fmt == "msgpack":
            pytest.importorskip("msgpack")
        payload = snapshot.to_payload(fmt)
        restored = type(snapshot).from_payload(payload, fmt)
        assert restored.n_cells == snapshot.n_cells
        assert restored.timestamp == snapshot.timestamp
        assert np.array_equal(restored["keys"], snapshot["keys"])

