"""Pose providers, extrinsics and per-point motion compensation (deskew).

A :class:`PoseProvider` answers one question: where was the sensor (or the
vehicle base frame) at time ``t``? The default implementations are pure numpy
so the live path has no ROS dependency; :class:`TfPoseProvider` imports ROS
lazily and is only usable when ``rclpy`` / ``tf2_ros`` are installed.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..config import ExtrinsicConfig
from ..geometry import compose_pose, identity_pose, transform_points
from ..types import PointCloud


@runtime_checkable
class PoseProvider(Protocol):
    """Map ``timestamp`` to a 4x4 ``map <- base`` transform."""

    def pose_at(self, timestamp: float) -> np.ndarray | None: ...


class StaticPose:
    """A sensor that never moves (useful for a parked vehicle or a desk)."""

    def __init__(self, pose: np.ndarray | None = None) -> None:
        self.pose = identity_pose() if pose is None else np.asarray(pose, dtype=np.float64)

    def pose_at(self, timestamp: float) -> np.ndarray:  # noqa: ARG002 - fixed pose
        return self.pose.copy()


def _matrix_to_quaternion(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path spherical interpolation between two unit quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + alpha * (b - a)
        norm = float(np.linalg.norm(out))
        return out / max(norm, 1e-12)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    return (np.sin((1 - alpha) * theta) * a + np.sin(alpha * theta) * b) / sin_theta


def interpolate_pose(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Linear translation + slerp rotation between two 4x4 poses."""
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - alpha) * a[:3, 3] + alpha * b[:3, 3]
    qa = _matrix_to_quaternion(a[:3, :3])
    qb = _matrix_to_quaternion(b[:3, :3])
    out[:3, :3] = _quaternion_to_matrix(slerp(qa, qb, alpha))
    return out


class OdometryBuffer:
    """Stamped pose ring buffer with SE(3) interpolation and extrapolation."""

    def __init__(self, capacity: int = 512, max_gap_s: float = 1.0) -> None:
        self.capacity = int(capacity)
        self.max_gap_s = float(max_gap_s)
        self._stamps: list[float] = []
        self._poses: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self._stamps)

    def clear(self) -> None:
        self._stamps.clear()
        self._poses.clear()

    def add(self, timestamp: float, pose: np.ndarray) -> None:
        t = float(timestamp)
        p = np.asarray(pose, dtype=np.float64)
        if self._stamps and t <= self._stamps[-1]:
            return
        self._stamps.append(t)
        self._poses.append(p)
        if len(self._stamps) > self.capacity:
            self._stamps.pop(0)
            self._poses.pop(0)

    def pose_at(self, timestamp: float) -> np.ndarray | None:
        if not self._stamps:
            return None
        t = float(timestamp)
        stamps = np.asarray(self._stamps)
        idx = int(np.searchsorted(stamps, t))
        if idx <= 0:
            return self._poses[0].copy()
        if idx >= len(stamps):
            if len(stamps) >= 2:
                t0, t1 = stamps[-2], stamps[-1]
                if t - t1 <= self.max_gap_s and t1 > t0:
                    v = (self._poses[-1][:3, 3] - self._poses[-2][:3, 3]) / (t1 - t0)
                    out = self._poses[-1].copy()
                    out[:3, 3] += v * (t - t1)
                    return out
            return self._poses[-1].copy()
        t0, t1 = stamps[idx - 1], stamps[idx]
        if t1 <= t0:
            return self._poses[idx].copy()
        alpha = (t - t0) / (t1 - t0)
        return interpolate_pose(self._poses[idx - 1], self._poses[idx], alpha)


class ConstantVelocityPoseProvider:
    """Wraps a provider and extrapolates briefly when odometry drops out."""

    def __init__(self, provider: PoseProvider, horizon_s: float = 0.5) -> None:
        self.provider = provider
        self.horizon_s = float(horizon_s)
        self._last_t: float | None = None
        self._last_pose: np.ndarray | None = None
        self._last_v: np.ndarray | None = None

    def pose_at(self, timestamp: float) -> np.ndarray | None:
        pose = self.provider.pose_at(timestamp)
        if pose is not None:
            if self._last_t is not None and timestamp > self._last_t and self._last_pose is not None:
                self._last_v = (pose[:3, 3] - self._last_pose[:3, 3]) / (timestamp - self._last_t)
            self._last_t = float(timestamp)
            self._last_pose = pose
            return pose
        if self._last_pose is None or self._last_t is None or self._last_v is None:
            return None
        if timestamp - self._last_t > self.horizon_s:
            return None
        out = self._last_pose.copy()
        out[:3, 3] += self._last_v * (timestamp - self._last_t)
        return out


class TfPoseProvider:
    """Look up ``map -> base_link`` from ROS 2 TF (lazy import)."""

    def __init__(
        self,
        target_frame: str = "map",
        source_frame: str = "base_link",
        timeout_s: float = 0.05,
        node: object | None = None,
    ) -> None:
        self.target_frame = target_frame
        self.source_frame = source_frame
        self.timeout_s = float(timeout_s)
        self._node = node

    def _ensure(self) -> None:
        if self._node is not None:
            return
        try:
            import rclpy  # noqa: F401
            from rclpy.node import Node
            from tf2_ros import Buffer, TransformListener
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "TfPoseProvider needs ROS 2 (rclpy + tf2_ros); install the [ros2] extra"
            ) from exc
        node = Node("fovea_tf_pose_provider")
        self._buffer = Buffer()
        self._listener = TransformListener(self._buffer, node)
        self._node = node

    def pose_at(self, timestamp: float) -> np.ndarray | None:  # pragma: no cover - needs ROS
        self._ensure()
        from rclpy.time import Time

        try:
            tf = self._buffer.lookup_transform(
                self.target_frame, self.source_frame, Time(seconds=float(timestamp)), timeout=self.timeout_s
            )
        except Exception:
            return None
        tr = tf.transform.translation
        rot = tf.transform.rotation
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = _quaternion_to_matrix(np.array([rot.w, rot.x, rot.y, rot.z]))
        pose[:3, 3] = [tr.x, tr.y, tr.z]
        return pose


def pose_map_lidar(pose_map_base: np.ndarray, extrinsic: ExtrinsicConfig | None = None) -> np.ndarray:
    """Compose ``map <- base`` with the configured ``base <- lidar`` extrinsic."""
    ext = ExtrinsicConfig() if extrinsic is None else extrinsic
    return compose_pose(pose_map_base, ext.as_matrix())


def deskew_cloud(
    cloud: PointCloud,
    sweep_start: float,
    provider: PoseProvider,
    extrinsic: ExtrinsicConfig | None = None,
    fallback_pose: np.ndarray | None = None,
) -> np.ndarray:
    """Transform each point with the pose interpolated at its own timestamp.

    Returns ``(N, 3)`` points in the map frame. Points are grouped by quantised
    timestamp so a provider is queried once per micro-batch, not once per point.
    """
    if cloud.point_times is None:
        pose = fallback_pose if fallback_pose is not None else identity_pose()
        return transform_points(pose_map_lidar(pose, extrinsic), cloud.xyz)

    # 1 ms buckets keep the number of provider lookups small while preserving
    # the motion profile of a 10 Hz rotating sweep.
    buckets = np.rint(np.asarray(cloud.point_times, dtype=np.float64) * 1000.0).astype(np.int64)
    out = np.empty_like(cloud.xyz, dtype=np.float32)
    for bucket in np.unique(buckets):
        mask = buckets == bucket
        t = sweep_start + float(bucket) / 1000.0
        bucket_pose: np.ndarray | None = provider.pose_at(t)
        if bucket_pose is None:
            bucket_pose = fallback_pose if fallback_pose is not None else identity_pose()
        out[mask] = transform_points(pose_map_lidar(bucket_pose, extrinsic), cloud.xyz[mask])
    return out


__all__ = [
    "ConstantVelocityPoseProvider",
    "OdometryBuffer",
    "PoseProvider",
    "StaticPose",
    "TfPoseProvider",
    "deskew_cloud",
    "interpolate_pose",
    "pose_map_lidar",
    "slerp",
]
