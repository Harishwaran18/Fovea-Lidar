from __future__ import annotations

import numpy as np

from fovea_lidar.sim import carla as carla_bridge


def test_status_reports_availability():
    status = carla_bridge.carla_status()
    assert status["installed"] is bool(carla_bridge.is_available())
    if not status["installed"]:
        assert status["version"] is None


def test_pose_conversion_left_handed_to_right_handed():
    class Loc:
        x, y, z = 1.0, 2.0, 3.0

    class Rot:
        yaw, pitch, roll = 90.0, 0.0, 0.0

    class Transform:
        location = Loc()
        rotation = Rot()

    pose = carla_bridge._pose_from_transform(Transform())
    assert np.allclose(pose[:3, 3], [1.0, -2.0, 3.0])
    # yaw of 90 deg (left-handed) maps to -90 deg in our frame
    assert np.isclose(np.degrees(np.arctan2(pose[1, 0], pose[0, 0])), -90.0)


def test_carla_source_without_client_raises_helpful_error(monkeypatch):
    if carla_bridge.is_available():
        return
    import pytest

    with pytest.raises(RuntimeError, match="CARLA is not installed"):
        carla_bridge.CarlaSource()
