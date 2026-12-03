"""CARLA bridge: LiDAR (optionally semantic) -> :class:`~fovea_lidar.types.Scan`.

The adapter is optional. Install the simulator client with
``pip install carla`` (or use the CARLA-provided wheel) and start a server, then
run ``fovea-lidar serve --source carla``. Everything else in the project works
without CARLA thanks to the built-in synthetic city.
"""

from __future__ import annotations

import queue
from typing import Any

import numpy as np

from ..config import SourceConfig
from ..geometry import pose_from_xy_yaw
from ..labels import CARLA_TAG_TO_LABEL, Label
from ..types import PointCloud, Scan

try:  # pragma: no cover - depends on an optional native package
    import carla
except Exception:  # noqa: BLE001 - any import failure means "not installed"
    carla = None


def is_available() -> bool:
    return carla is not None


def carla_status() -> dict[str, Any]:
    return {
        "installed": is_available(),
        "version": getattr(carla, "__version__", None) if carla is not None else None,
    }


def _pose_from_transform(transform: Any) -> np.ndarray:
    """CARLA (left-handed, x-forward/y-right) -> our (x-forward/y-left) frame."""
    yaw = np.radians(transform.rotation.yaw)
    pitch = np.radians(transform.rotation.pitch)
    roll = np.radians(transform.rotation.roll)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rot = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    flip = np.diag([1.0, -1.0, 1.0])
    pose = np.eye(4)
    pose[:3, :3] = flip @ rot @ flip
    pose[:3, 3] = [transform.location.x, -transform.location.y, transform.location.z]
    return pose


class CarlaSource:
    """Synchronous CARLA client producing LiDAR sweeps."""

    def __init__(self, cfg: SourceConfig | None = None) -> None:
        if carla is None:
            raise RuntimeError(
                "CARLA is not installed. Install the client (pip install carla) and start a "
                "server, or use --source synthetic."
            )
        self.cfg = cfg or SourceConfig()
        self.client = carla.Client(self.cfg.carla_host, self.cfg.carla_port)
        self.client.set_timeout(self.cfg.carla_timeout)
        self.world = self.client.get_world()
        self.actor: Any = None
        self.sensor: Any = None
        self._queue: queue.Queue[Any] = queue.Queue()
        self._setup()

    def _setup(self) -> None:
        world = self.world
        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.filter("vehicle.*")[0]
        spawn = world.get_map().get_spawn_points()[0]
        self.actor = world.spawn_actor(vehicle_bp, spawn)
        lidar_bp = bp_lib.find("sensor.lidar.ray_cast_semantic")
        lidar_bp.set_attribute("range", str(float(self.cfg.max_range) if hasattr(self.cfg, "max_range") else "100"))
        lidar_bp.set_attribute("channels", str(self.cfg.beams))
        lidar_bp.set_attribute("points_per_second", str(self.cfg.beams * 5000))
        lidar_bp.set_attribute("rotation_frequency", "10")
        lidar_bp.set_attribute("upper_fov", "12")
        lidar_bp.set_attribute("lower_fov", "-25")
        transform = carla.Transform(carla.Location(x=0.0, z=2.0))
        self.sensor = world.spawn_actor(lidar_bp, transform, attach_to=self.actor)
        self.sensor.listen(self._queue.put)

    def _convert(self, measurement: Any) -> Scan:
        detections = measurement.detections if hasattr(measurement, "detections") else None
        if detections is not None:
            n = len(detections)
            xyz = np.empty((n, 3), np.float32)
            tags = np.empty(n, np.int32)
            intensity = np.empty(n, np.float32)
            for i, det in enumerate(detections):
                p = det.point
                xyz[i] = (p.x, -p.y, p.z)
                tags[i] = det.object_tag
                intensity[i] = float(getattr(det, "cos_inc_angle", 0.5))
            labels = np.array([CARLA_TAG_TO_LABEL.get(int(t), Label.UNKNOWN) for t in tags], np.uint8)
        else:  # pragma: no cover - classic lidar path
            raw = np.frombuffer(measurement.raw_data, dtype=np.float32).reshape(-1, 4)
            xyz = np.ascontiguousarray(raw[:, :3] * np.array([1.0, -1.0, 1.0], np.float32)).reshape(-1, 3)
            intensity = np.ascontiguousarray(raw[:, 3]).reshape(-1)
            labels = None
        pose = _pose_from_transform(measurement.transform)
        stamp = float(getattr(measurement, "timestamp", 0.0))
        return Scan(
            points=PointCloud(xyz, intensity=intensity, labels=labels),
            timestamp=stamp,
            pose=pose,
            source="carla",
        )

    def next(self) -> Scan | None:  # pragma: no cover - needs a live server
        try:
            measurement = self._queue.get(timeout=self.cfg.carla_timeout)
        except queue.Empty:
            return None
        return self._convert(measurement)

    def reset(self) -> None:  # pragma: no cover
        return None

    def close(self) -> None:  # pragma: no cover
        if self.sensor is not None:
            self.sensor.stop()
            self.sensor.destroy()
        if self.actor is not None:
            self.actor.destroy()

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "kind": "carla",
            "host": self.cfg.carla_host,
            "port": self.cfg.carla_port,
            "sensor": "ray_cast_semantic",
        }


__all__ = ["CarlaSource", "carla_status", "is_available"]


def _unused() -> np.ndarray:
    # keep pose_from_xy_yaw importable for downstream scripts that build poses
    return pose_from_xy_yaw(0.0, 0.0, 0.0)
