"""Optional ROS 2 adapter.

The core package never imports ROS. :class:`Ros2Source` converts
``sensor_msgs/PointCloud2`` + ``nav_msgs/Odometry`` into the internal
:class:`~fovea_lidar.types.Scan`; :class:`Ros2Node` runs the mapping pipeline and
publishes the map back as ``PointCloud2`` and ``OccupancyGrid``.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from ..config import AppConfig, SourceConfig
from ..types import PointCloud, Scan

_DATATYPES = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def pointcloud2_to_cloud(msg: Any) -> PointCloud:
    """Convert a ``sensor_msgs/PointCloud2``-like object to a :class:`PointCloud`."""
    fields = {field.name: field for field in msg.fields}
    if not {"x", "y", "z"} <= set(fields):
        raise ValueError("PointCloud2 is missing x/y/z fields")
    names: list[str] = []
    formats: list[Any] = []
    offsets: list[int] = []
    for name in ("x", "y", "z", "intensity", "time"):
        field = fields.get(name)
        if field is None:
            continue
        names.append(name)
        formats.append(_DATATYPES[int(field.datatype)])
        offsets.append(int(field.offset))
    dtype = np.dtype(  # type: ignore[call-overload]
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": int(msg.point_step)}
    )
    raw = np.frombuffer(bytes(msg.data), dtype=dtype, count=int(msg.width) * int(msg.height))
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)
    intensity = raw["intensity"].astype(np.float32) if "intensity" in names else None
    point_times = raw["time"].astype(np.float64) if "time" in names else None
    return PointCloud(xyz, intensity=intensity, point_times=point_times)


def odom_to_pose(msg: Any) -> np.ndarray:
    """Convert a ``nav_msgs/Odometry``-like object to a 4x4 pose."""
    pose = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose
    p = pose.position
    q = pose.orientation
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        rot = np.eye(3)
    else:
        x, y, z, w = x / n, y / n, z / n, w / n
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = [float(p.x), float(p.y), float(p.z)]
    return out


def stamp_to_seconds(stamp: Any) -> float:
    return float(getattr(stamp, "sec", 0)) + float(getattr(stamp, "nanosec", 0)) * 1e-9


class Ros2Source:
    """ROS 2 ``PointCloud2`` + ``Odometry`` source (requires ``rclpy``)."""

    def __init__(self, cfg: SourceConfig | None = None, node: Any | None = None) -> None:
        self.cfg = cfg or SourceConfig(kind="ros2")
        self._node = node
        self._owns_node = node is None
        self._latest: Scan | None = None
        self._new = False
        self._pose = np.eye(4, dtype=np.float64)
        if node is None:
            self._create_node()

    def _create_node(self) -> None:  # pragma: no cover - needs ROS
        try:
            import rclpy
            from nav_msgs.msg import Odometry
            from rclpy.node import Node
            from sensor_msgs.msg import PointCloud2
        except ImportError as exc:
            raise ImportError(
                "source.kind='ros2' needs ROS 2; source the ROS environment and install rclpy"
            ) from exc
        self._rclpy = rclpy
        self._PointCloud2 = PointCloud2
        self._Odometry = Odometry
        if not rclpy.ok():
            rclpy.init()
        self._node = Node("fovea_lidar_source")
        self._node.create_subscription(PointCloud2, self.cfg.topic, self._on_cloud, 10)
        self._node.create_subscription(Odometry, self.cfg.pose_topic, self._on_odom, 10)

    def _on_odom(self, msg: Any) -> None:  # pragma: no cover - needs ROS
        self._pose = odom_to_pose(msg)

    def _on_cloud(self, msg: Any) -> None:  # pragma: no cover - needs ROS
        cloud = pointcloud2_to_cloud(msg)
        self._latest = Scan(
            points=cloud,
            timestamp=stamp_to_seconds(msg.header.stamp),
            pose=self._pose.copy(),
            frame_id=msg.header.frame_id,
            source="ros2",
        )
        self._new = True

    def next(self) -> Scan | None:  # pragma: no cover - needs ROS
        if self._node is None:
            return None
        self._rclpy.spin_once(self._node, timeout_sec=0.05)
        if self._new:
            self._new = False
            return self._latest
        return None

    def reset(self) -> None:
        self._new = False
        self._latest = None

    def close(self) -> None:  # pragma: no cover - needs ROS
        if self._owns_node and self._node is not None:
            self._node.destroy_node()

    @property
    def metadata(self) -> dict[str, Any]:
        return {"kind": "ros2", "topic": self.cfg.topic, "pose_topic": self.cfg.pose_topic}


class Ros2Node:
    """End-to-end ROS 2 node: subscribe to LiDAR, publish the foveated map."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.source = Ros2Source(self.config.source)
        from ..pipeline import FoveaPipeline
        from .publishers import RateLimitedPublisher, Ros2Publisher

        self.pipeline = FoveaPipeline(self.config)
        self._map_publisher = Ros2Publisher(self.config.output.topic)
        self.publisher = RateLimitedPublisher(self._map_publisher, self.config.output.rate_hz)
        self.stats_pub = None
        self._last_stats = 0.0
        try:
            from std_msgs.msg import String

            self.stats_pub = self._map_publisher.node.create_publisher(
                String, self.config.output.topic + "/stats", 10
            )
        except ImportError:  # pragma: no cover - minimal ROS install
            self.stats_pub = None

    def run(self) -> None:  # pragma: no cover - needs ROS
        while True:
            scan = self.source.next()
            if scan is None:
                continue
            try:
                result = self.pipeline.process(scan)
            except ValueError:
                continue
            self.publisher.publish(result.snapshot)
            now = time.monotonic()
            if self.stats_pub is not None and now - self._last_stats >= 1.0:
                from std_msgs.msg import String

                payload = {
                    "frame": result.stats.get("frame", 0),
                    "fps": result.stats.get("fps", 0.0),
                    "points": result.stats.get("points", 0),
                    "cells": result.stats.get("n_cells", 0),
                    "segmenter": result.stats.get("segmenter", "-"),
                }
                self.stats_pub.publish(String(data=json.dumps(payload)))
                self._last_stats = now

    def close(self) -> None:  # pragma: no cover - needs ROS
        self.publisher.close()
        self.source.close()


__all__ = ["Ros2Node", "Ros2Source", "odom_to_pose", "pointcloud2_to_cloud", "stamp_to_seconds"]
