"""Publish the 2.5D map to another process, ECU or robotics stack.

Publishers are independent of the renderer: the real-time runner calls them at
``output.rate_hz`` while the dashboard keeps drawing at its own rate.
"""

from __future__ import annotations

import socket
import struct
import time
from typing import Protocol, runtime_checkable

from ..config import OutputConfig
from ..grid.elevation import MapSnapshot

UDP_MAGIC = b"FVM1"
UDP_HEADER = struct.Struct("<4sIHH")  # magic, message id, chunk index, chunk count


@runtime_checkable
class Publisher(Protocol):
    def publish(self, snapshot: MapSnapshot) -> None: ...

    def close(self) -> None: ...


class UdpPublisher:
    """Chunked UDP datagrams; a consumer reassembles by ``message id``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7600,
        format: str = "npz",
        max_datagram: int = 1400,
    ) -> None:
        self.address = (host, int(port))
        self.format = format
        self.max_chunk = max(256, int(max_datagram) - UDP_HEADER.size)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._msg_id = 0
        self.sent_bytes = 0
        self.sent_messages = 0

    def publish(self, snapshot: MapSnapshot) -> None:
        payload = snapshot.to_payload(self.format)
        chunks = [payload[i : i + self.max_chunk] for i in range(0, len(payload), self.max_chunk)]
        msg_id = self._msg_id & 0xFFFFFFFF
        for index, chunk in enumerate(chunks):
            packet = UDP_HEADER.pack(UDP_MAGIC, msg_id, index, len(chunks)) + chunk
            self._sock.sendto(packet, self.address)
        self._msg_id += 1
        self.sent_messages += 1
        self.sent_bytes += len(payload)

    def close(self) -> None:
        self._sock.close()


class ZmqPublisher:
    """ZeroMQ PUB socket; requires the optional ``pyzmq`` package."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:7600", format: str = "npz") -> None:
        try:
            import zmq
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("ZmqPublisher needs pyzmq; install the [zmq] extra") from exc
        self._zmq = zmq
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.bind(endpoint)
        self.format = format

    def publish(self, snapshot: MapSnapshot) -> None:
        self._socket.send(snapshot.to_payload(self.format))

    def close(self) -> None:
        self._socket.close(linger=0)


class Ros2Publisher:
    """Publish the map as ``sensor_msgs/PointCloud2`` + ``nav_msgs/OccupancyGrid``.

    Imports are lazy so the core package installs without ROS 2.
    """

    def __init__(self, topic: str = "/fovea/map", frame_id: str = "map") -> None:
        try:
            import rclpy
            from nav_msgs.msg import OccupancyGrid
            from rclpy.node import Node
            from sensor_msgs.msg import PointCloud2, PointField
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Ros2Publisher needs ROS 2; install the [ros2] extra") from exc
        self._rclpy = rclpy
        self._PointCloud2 = PointCloud2
        self._PointField = PointField
        self._OccupancyGrid = OccupancyGrid
        self.node = Node("fovea_map_publisher")
        self.cloud_pub = self.node.create_publisher(PointCloud2, topic, 10)
        self.grid_pub = self.node.create_publisher(OccupancyGrid, topic + "/occupancy", 10)
        self.frame_id = frame_id

    def publish(self, snapshot: MapSnapshot) -> None:  # pragma: no cover - needs ROS
        import numpy as np

        fields = [
            self._PointField(name="x", offset=0, datatype=self._PointField.FLOAT32, count=1),
            self._PointField(name="y", offset=4, datatype=self._PointField.FLOAT32, count=1),
            self._PointField(name="z", offset=8, datatype=self._PointField.FLOAT32, count=1),
            self._PointField(name="intensity", offset=12, datatype=self._PointField.FLOAT32, count=1),
        ]
        n = snapshot.n_cells
        data = np.zeros((n, 4), dtype=np.float32)
        if n:
            data[:, 0] = snapshot["cx"] + snapshot.origin[0]
            data[:, 1] = snapshot["cy"] + snapshot.origin[1]
            data[:, 2] = snapshot["ground_z"]
            data[:, 3] = snapshot["confidence"]
        msg = self._PointCloud2()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.height = 1
        msg.width = n
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = 16 * n
        msg.data = data.tobytes()
        self.cloud_pub.publish(msg)

        grid = self._OccupancyGrid()
        grid.header = msg.header
        grid.info.resolution = float(snapshot.ground_res)
        grid.info.width = n
        grid.info.height = 1
        grid.info.origin.position.x = float(snapshot.origin[0])
        grid.info.origin.position.y = float(snapshot.origin[1])
        grid.data = [0 if v else 100 for v in snapshot["traversable"]] if n else []
        self.grid_pub.publish(grid)

    def close(self) -> None:  # pragma: no cover - needs ROS
        self.node.destroy_node()


class RateLimitedPublisher:
    """Wrap a publisher and forward at most ``rate_hz`` messages per second."""

    def __init__(self, publisher: Publisher, rate_hz: float) -> None:
        self.publisher = publisher
        self.period = 1.0 / float(rate_hz)
        self._last = 0.0
        self.sent = 0
        self.skipped = 0

    def publish(self, snapshot: MapSnapshot) -> None:
        now = time.monotonic()
        if now - self._last < self.period:
            self.skipped += 1
            return
        self._last = now
        self.publisher.publish(snapshot)
        self.sent += 1

    def close(self) -> None:
        self.publisher.close()


def make_publishers(cfg: OutputConfig) -> list[Publisher]:
    """Build the configured publisher, or an empty list when disabled."""
    if not cfg.publish:
        return []
    if cfg.transport == "zmq":
        inner: Publisher = ZmqPublisher(f"tcp://{cfg.host}:{cfg.port}", cfg.format)
    elif cfg.transport == "ros2":
        inner = Ros2Publisher(cfg.topic)
    else:
        inner = UdpPublisher(cfg.host, cfg.port, cfg.format)
    return [RateLimitedPublisher(inner, cfg.rate_hz)]


__all__ = [
    "Publisher",
    "RateLimitedPublisher",
    "Ros2Publisher",
    "UdpPublisher",
    "ZmqPublisher",
    "make_publishers",
]
