from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from fovea_lidar.config import AppConfig, ExtrinsicConfig, PipelineConfig, SourceConfig
from fovea_lidar.grid.elevation import ElevationMap
from fovea_lidar.labels import Label
from fovea_lidar.pipeline import FoveaPipeline
from fovea_lidar.runtime.pose import (
    ConstantVelocityPoseProvider,
    OdometryBuffer,
    deskew_cloud,
    interpolate_pose,
    pose_map_lidar,
)
from fovea_lidar.runtime.publishers import UDP_HEADER, UDP_MAGIC, RateLimitedPublisher, UdpPublisher
from fovea_lidar.runtime.realtime import RealtimeRunner
from fovea_lidar.runtime.validation import InvalidScanError, SensorWatchdog, validate_scan
from fovea_lidar.sim.sources import make_source
from fovea_lidar.types import PointCloud, Scan


def _scan(xyz: np.ndarray, timestamp: float = 1.0, pose: np.ndarray | None = None) -> Scan:
    return Scan(
        PointCloud(np.asarray(xyz, np.float32)),
        timestamp=timestamp,
        pose=np.eye(4) if pose is None else pose,
    )


def test_odometry_interpolation_midpoint():
    buf = OdometryBuffer(max_gap_s=0.5)
    a = np.eye(4)
    b = np.eye(4)
    b[:3, 3] = [10.0, 0.0, 0.0]
    buf.add(0.0, a)
    buf.add(1.0, b)
    mid = buf.pose_at(0.5)
    assert mid is not None
    assert mid[0, 3] == pytest.approx(5.0)
    assert buf.pose_at(-1.0)[0, 3] == pytest.approx(0.0)
    assert buf.pose_at(2.0)[0, 3] == pytest.approx(10.0)


def test_odometry_extrapolates_short_gap_only():
    buf = OdometryBuffer(max_gap_s=0.5)
    a = np.eye(4)
    b = np.eye(4)
    b[:3, 3] = [1.0, 0.0, 0.0]
    buf.add(0.0, a)
    buf.add(1.0, b)
    assert buf.pose_at(1.2)[0, 3] == pytest.approx(1.2, abs=1e-9)
    assert buf.pose_at(2.0)[0, 3] == pytest.approx(1.0)


def test_interpolate_pose_rotates_shortest_path():
    a = np.eye(4)
    b = np.eye(4)
    angle = np.radians(90.0)
    b[:3, :3] = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    mid = interpolate_pose(a, b, 0.5)
    assert mid[0, 0] == pytest.approx(np.cos(np.radians(45.0)), abs=1e-6)


def test_constant_velocity_provider_extrapolates():
    class FlakyPose:
        def __init__(self):
            self.value = np.eye(4)

        def pose_at(self, timestamp):
            return None if self.value is None else self.value.copy()

    base = FlakyPose()
    provider = ConstantVelocityPoseProvider(base, horizon_s=0.5)
    base.value = np.eye(4)
    assert provider.pose_at(0.0) is not None
    moved = np.eye(4)
    moved[:3, 3] = [1, 0, 0]
    base.value = moved
    assert provider.pose_at(1.0) is not None
    base.value = None
    out = provider.pose_at(1.2)
    assert out is not None and out[0, 3] == pytest.approx(1.2)
    assert provider.pose_at(2.0) is None


def test_deskew_cloud_moves_points_by_timestamp():
    cloud = PointCloud(
        np.array([[10, 0, 0], [0, 10, 0], [5, 5, 0]], np.float32),
        point_times=np.array([0.0, 0.05, 0.1]),
    )
    buf = OdometryBuffer()
    start = np.eye(4)
    end = np.eye(4)
    end[:3, 3] = [1, 0, 0]
    buf.add(0.0, start)
    buf.add(0.1, end)
    out = deskew_cloud(cloud, 0.0, buf)
    assert np.allclose(out[:, 0] - cloud.xyz[:, 0], [0.0, 0.5, 1.0])


def test_pose_map_lidar_applies_extrinsic():
    pose = np.eye(4)
    pose[:3, 3] = [1, 2, 3]
    ext = ExtrinsicConfig(lidar_to_base_xyz=[1.0, 0.0, 0.0])
    out = pose_map_lidar(pose, ext)
    assert np.allclose(out[:3, 3], [2, 2, 3])


def test_validate_scan_rejects_bad_inputs():
    cfg = PipelineConfig(min_points=2)
    source = SourceConfig()
    assert validate_scan(_scan([[0, 0, 0]]), cfg, source, None).startswith("too few points")
    assert validate_scan(_scan([[0, 0, 0], [1, 1, 1]]), cfg, source, None) is None
    assert validate_scan(_scan([[0, 0, 0], [np.nan, 1, 1]]), cfg, source, None) == "non-finite coordinates"
    assert validate_scan(
        _scan([[0, 0, 0], [1, 1, 1]], timestamp=1.0), cfg, source, 2.0
    ).startswith("duplicate or out-of-order")
    assert validate_scan(
        _scan([[0, 0, 0], [1, 1, 1]], timestamp=1e8 + 1.0), cfg, source, 1e8, now=2e8
    ).startswith("stale scan")


def test_watchdog_marks_stale():
    watchdog = SensorWatchdog(timeout_s=0.02)
    time.sleep(0.03)
    assert watchdog.status()["stale"] is True
    watchdog.mark()
    assert watchdog.status()["stale"] is False
    time.sleep(0.05)
    assert watchdog.status()["stale"] is True


def _snapshot():
    cfg = AppConfig().replace(**{"foveation.cell_sizes": [0.5], "foveation.radii": [20.0]})
    elevation = ElevationMap(cfg.foveation, cfg.map)
    cloud = PointCloud(
        np.array([[1, 1, 0], [1.1, 1.1, 1], [5, 5, 0]], np.float32),
        labels=np.array([Label.ROAD, Label.VEHICLE, Label.ROAD], np.uint8),
    )
    return elevation.update(cloud, cloud.labels)


def test_udp_publisher_roundtrip():
    snapshot = _snapshot()
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(1.0)
    port = receiver.getsockname()[1]
    publisher = UdpPublisher("127.0.0.1", port, "npz", max_datagram=512)
    try:
        publisher.publish(snapshot)
        chunks: dict[int, bytes] = {}
        total = None
        while total is None or len(chunks) < total:
            packet, _ = receiver.recvfrom(2048)
            magic, msg_id, index, count = UDP_HEADER.unpack(packet[: UDP_HEADER.size])
            assert magic == UDP_MAGIC and msg_id == 0
            chunks[index] = packet[UDP_HEADER.size :]
            total = count
        payload = b"".join(chunks[i] for i in range(total))
        restored = type(snapshot).from_payload(payload, "npz")
        assert restored.n_cells == snapshot.n_cells
        assert np.allclose(restored["cx"], snapshot["cx"])
    finally:
        publisher.close()
        receiver.close()


def test_rate_limited_publisher_skips():
    class Counter:
        def __init__(self):
            self.calls = 0

        def publish(self, snapshot):
            self.calls += 1

        def close(self):
            pass

    inner = Counter()
    publisher = RateLimitedPublisher(inner, rate_hz=1.0)
    publisher.publish(_snapshot())
    publisher.publish(_snapshot())
    assert inner.calls == 1
    assert publisher.skipped == 1


def test_realtime_runner_processes_frames_and_records(tmp_path):
    cfg = AppConfig.load("configs/fast.yaml").replace(
        **{
            "model.arch": "classical",
            "pipeline.warmup_frames": 0,
            "source.frames": 8,
            "source.beams": 8,
            "source.azimuth_bins": 64,
            "pipeline.target_hz": 50.0,
            "output.publish": False,
        }
    )
    record = tmp_path / "run.npz"
    runner = RealtimeRunner(cfg, source=make_source(cfg.source), record_path=record, target_hz=50.0)
    stats = runner.run(max_frames=5)
    assert stats["processed"] == 5
    assert stats["invalid"] == 0
    assert stats["queue_depth"] <= stats["queue_size"]
    assert stats["sensor_to_map_ms_p95"] >= 0.0
    assert record.exists()
    from fovea_lidar.io.replay import ReplayReader

    assert len(ReplayReader(record)) == 5


def test_pipeline_raises_invalid_scan():
    cfg = AppConfig().replace(**{"model.arch": "classical", "pipeline.min_points": 4})
    from fovea_lidar.pipeline import FoveaPipeline

    pipeline = FoveaPipeline(cfg)
    with pytest.raises(InvalidScanError):
        pipeline.process(_scan([[0, 0, 0]], timestamp=1.0))


def test_pipeline_falls_back_to_classical(tmp_path):
    cfg = AppConfig().replace(
        **{"model.arch": "pointnet", "model.checkpoint": str(tmp_path / "missing.pt")}
    )
    from fovea_lidar.pipeline import FoveaPipeline

    pipeline = FoveaPipeline(cfg)
    assert type(pipeline.segmenter).__name__ == "ClassicalSegmenter"
    assert pipeline.segmenter_error is not None


def test_probe_falls_back_on_slow_segmenter():
    from fovea_lidar.config import ModelConfig
    from fovea_lidar.pipeline import FoveaPipeline

    class SlowSegmenter:
        def predict(self, cloud):
            time.sleep(0.02)
            return np.zeros(len(cloud), np.uint8)

        @property
        def name(self):
            return "slow"

    cfg = AppConfig().replace(
        **{"pipeline.max_latency_ms": 1.0, "pipeline.probe_segmenter": True}
    )
    pipeline = FoveaPipeline(cfg, segmenter=SlowSegmenter())
    assert type(pipeline.segmenter).__name__ == "ClassicalSegmenter"
    assert "budget" in (pipeline.segmenter_error or "")
    assert ModelConfig().max_points > 0


def test_output_transport_validation():
    from fovea_lidar.config import OutputConfig

    assert OutputConfig(transport="zmq").transport == "zmq"
    with pytest.raises(ValueError):
        OutputConfig(transport="carrier-pigeon")


def test_replay_source_reads_clip(tmp_path):
    from fovea_lidar.io.replay import ReplaySource, ReplayWriter
    from fovea_lidar.sim.sources import make_source

    cfg = AppConfig.load("configs/fast.yaml").replace(
        **{"source.frames": 3, "source.beams": 8, "source.azimuth_bins": 64}
    )
    source = make_source(cfg.source)
    writer = ReplayWriter()
    for _ in range(3):
        scan = source.next()
        assert scan is not None
        writer.append(scan)
    path = writer.save(tmp_path / "clip.npz")
    replay = ReplaySource(path)
    assert replay.cfg.frames == 3
    assert len(list(iter(replay.next, None))) == 3
    assert replay.metadata["paced"] is False


def test_runner_drops_when_consumer_slow():
    class SlowSegmenter:
        def predict(self, cloud):
            time.sleep(0.03)
            return np.zeros(len(cloud), np.uint8)

        @property
        def name(self):
            return "slow"

    cfg = AppConfig.load("configs/fast.yaml").replace(
        **{
            "pipeline.warmup_frames": 0,
            "pipeline.probe_segmenter": False,
            "pipeline.queue_size": 1,
            "pipeline.target_hz": 100.0,
            "source.frames": 40,
            "source.beams": 4,
            "source.azimuth_bins": 32,
            "output.publish": False,
        }
    )
    pipeline = FoveaPipeline(cfg, segmenter=SlowSegmenter())
    runner = RealtimeRunner(cfg, source=make_source(cfg.source), pipeline=pipeline, target_hz=100.0)
    stats = runner.run(max_frames=4)
    assert stats["processed"] >= 4
    assert stats["dropped"] > 0
    assert stats["queue_depth"] <= stats["queue_size"]
    assert stats["sensor_to_map_ms_p95"] < 200.0
