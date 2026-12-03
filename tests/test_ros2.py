from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fovea_lidar.runtime.ros2_node import odom_to_pose, pointcloud2_to_cloud, stamp_to_seconds


def _cloud2(points: np.ndarray, intensities: np.ndarray) -> SimpleNamespace:
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "intensity"],
            "formats": [np.float32, np.float32, np.float32, np.float32],
            "offsets": [0, 4, 8, 12],
            "itemsize": 16,
        }
    )
    data = np.zeros(len(points), dtype=dtype)
    data["x"], data["y"], data["z"] = points[:, 0], points[:, 1], points[:, 2]
    data["intensity"] = intensities
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7),
        SimpleNamespace(name="y", offset=4, datatype=7),
        SimpleNamespace(name="z", offset=8, datatype=7),
        SimpleNamespace(name="intensity", offset=12, datatype=7),
    ]
    return SimpleNamespace(
        fields=fields,
        point_step=16,
        width=len(points),
        height=1,
        data=data.tobytes(),
        header=SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=500_000_000), frame_id="lidar"),
    )


def test_pointcloud2_conversion():
    points = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    cloud = pointcloud2_to_cloud(_cloud2(points, np.array([0.5, 0.7], np.float32)))
    assert cloud.n == 2
    assert np.allclose(cloud.xyz, points)
    assert np.allclose(cloud.intensity, [0.5, 0.7])


def test_pointcloud2_requires_xyz():
    msg = SimpleNamespace(fields=[SimpleNamespace(name="intensity", offset=0, datatype=7)])
    with pytest.raises(ValueError):
        pointcloud2_to_cloud(msg)


def test_odom_to_pose_translation_and_yaw():
    yaw = np.radians(90.0)
    msg = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=1.0, y=2.0, z=3.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=np.sin(yaw / 2), w=np.cos(yaw / 2)),
            )
        )
    )
    pose = odom_to_pose(msg)
    assert np.allclose(pose[:3, 3], [1, 2, 3])
    assert pose[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert pose[1, 0] == pytest.approx(1.0, abs=1e-6)


def test_stamp_to_seconds():
    assert stamp_to_seconds(SimpleNamespace(sec=2, nanosec=500_000_000)) == pytest.approx(2.5)
