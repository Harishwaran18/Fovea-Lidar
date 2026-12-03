from __future__ import annotations

import socket

import numpy as np
import pytest

from fovea_lidar.config import SourceConfig
from fovea_lidar.io.live import (
    OusterDecoder,
    UdpScanSource,
    VelodyneDecoder,
    encode_frame,
    encode_ouster_packets,
    encode_velodyne_packets,
    make_decoder,
)
from fovea_lidar.types import PointCloud

VELODYNE_ANGLES = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], float)
OUSTER_ANGLES = np.linspace(-22.5, 22.5, 64)


def _ring(angles: np.ndarray, azimuths: np.ndarray, radius: float = 10.0) -> PointCloud:
    pts = []
    for azimuth in azimuths:
        for elevation in angles:
            a, e = np.radians(azimuth), np.radians(elevation)
            pts.append(
                [radius * np.cos(e) * np.cos(a), radius * np.cos(e) * np.sin(a), radius * np.sin(e)]
            )
    return PointCloud(np.asarray(pts, np.float32), intensity=np.ones(len(pts), np.float32))


def _nearest_error(a: np.ndarray, b: np.ndarray) -> float:
    distances = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))
    return float(distances.min(axis=1).max())


def test_frame_roundtrip():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-20, 20, (100, 3)).astype(np.float32)
    intensity = rng.random(100).astype(np.float32)
    packet = encode_frame(PointCloud(xyz, intensity=intensity), timestamp=12.5)
    decoded = make_decoder("frame").decode(packet)
    assert decoded is not None
    assert decoded.timestamp == pytest.approx(12.5)
    assert np.allclose(decoded.xyz, xyz)
    assert np.allclose(decoded.intensity, intensity)


def test_velodyne_roundtrip():
    cloud = _ring(VELODYNE_ANGLES, np.arange(0.0, 360.0, 30.0))
    packets = list(encode_velodyne_packets(cloud, azimuth_bins=360))
    decoded = [VelodyneDecoder().decode(packet) for packet in packets]
    xyz = np.concatenate([d.xyz for d in decoded if d is not None])
    assert len(xyz) == cloud.n
    assert _nearest_error(cloud.xyz, xyz) < 0.01


def test_ouster_roundtrip():
    cloud = _ring(OUSTER_ANGLES, np.arange(0.0, 360.0, 30.0))
    packets = list(encode_ouster_packets(cloud, azimuth_bins=360))
    decoded = [OusterDecoder(channels=64).decode(packet) for packet in packets]
    xyz = np.concatenate([d.xyz for d in decoded if d is not None])
    assert len(xyz) == cloud.n
    assert _nearest_error(cloud.xyz, xyz) < 1e-3


def test_decoders_ignore_malformed_packets():
    assert VelodyneDecoder().decode(b"") is None
    assert OusterDecoder(channels=64).decode(b"\x00" * 4) is None
    assert make_decoder("frame").decode(b"nope") is None


def test_make_decoder_models():
    assert isinstance(make_decoder("velodyne", "vlp-32"), VelodyneDecoder)
    assert isinstance(make_decoder("ouster", "os1-64"), OusterDecoder)


def _udp_source(decoder, timeout_s: float = 0.5) -> UdpScanSource:
    return UdpScanSource(
        SourceConfig(kind="udp"), decoder=decoder, host="127.0.0.1", port=0, timeout_s=timeout_s
    )


def test_udp_source_assembles_sweeps():
    cloud = _ring(VELODYNE_ANGLES, np.arange(0.0, 360.0, 10.0))
    packets = list(encode_velodyne_packets(cloud, azimuth_bins=360))
    source = _udp_source(make_decoder("velodyne"))
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for packet in packets + packets:
            client.sendto(packet, ("127.0.0.1", source.bound_port))
        scan = source.next()
        assert scan is not None
        assert scan.n >= cloud.n
        assert scan.points.point_times is not None
        assert scan.points.point_times.max() > 0.05
    finally:
        client.close()
        source.close()


def test_udp_source_times_out_partial_sweep():
    cloud = _ring(VELODYNE_ANGLES, np.arange(0.0, 90.0, 10.0))
    packets = list(encode_velodyne_packets(cloud, azimuth_bins=360))
    source = _udp_source(make_decoder("velodyne"), timeout_s=0.05)
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for packet in packets:
            client.sendto(packet, ("127.0.0.1", source.bound_port))
        assert source.next() is None
        assert source.metadata["dropped_sweeps"] == 1
    finally:
        client.close()
        source.close()
