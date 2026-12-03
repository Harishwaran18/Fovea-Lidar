"""Live LiDAR input over UDP, plus synthetic packet encoders for tests.

Two vendor wire formats are supported out of the box: Velodyne (VLP-16/32
style 12-byte blocks) and Ouster (16-byte channel records). Devices that emit a
whole frame per datagram (or over ZeroMQ) use :class:`NumpyFrameDecoder`.

Everything here is numpy + the standard library; no vendor SDK is required.
The encoders at the bottom turn a :class:`PointCloud` into valid packets so the
decoders, the UDP source and the whole live path can be exercised without
hardware.
"""

from __future__ import annotations

import select
import socket
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..config import SourceConfig
from ..types import PointCloud, Scan

VELODYNE_VERTICAL_ANGLES = np.array(
    [-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], dtype=np.float64
)
VELODYNE_BLOCK_SIZE = 100
VELODYNE_BLOCKS_PER_PACKET = 12
VELODYNE_CHANNELS = 32
VELODYNE_PACKET_SIZE = VELODYNE_BLOCKS_PER_PACKET * VELODYNE_BLOCK_SIZE + 4

FRAME_MAGIC = b"FVL1"
FRAME_HEADER_SIZE = 16


@dataclass
class DecodedPacket:
    """Points decoded from one datagram."""

    xyz: np.ndarray
    intensity: np.ndarray
    azimuth: np.ndarray
    relative_time: np.ndarray
    timestamp: float | None = None


@runtime_checkable
class PacketDecoder(Protocol):
    """Wire-format specific packet decoder."""

    sweep_period: float

    def decode(self, packet: bytes) -> DecodedPacket | None: ...

    def sweep_complete(self, state: dict[str, Any]) -> bool: ...


class _AzimuthWrapDetector:
    """Detects a full revolution from the azimuth sequence."""

    def sweep_complete(self, state: dict[str, Any]) -> bool:
        az = state.get("azimuth")
        last = state.get("last_azimuth")
        if az is None:
            return False
        state["last_azimuth"] = float(az)
        if last is None:
            return False
        return (float(last) - float(az)) > 5.0


class VelodyneDecoder(_AzimuthWrapDetector):
    """Velodyne VLP-16/32 UDP packets (12 x 100-byte data blocks)."""

    def __init__(
        self,
        vertical_angles: np.ndarray | None = None,
        channels: int = 16,
        sweep_period: float = 0.1,
    ) -> None:
        angles = VELODYNE_VERTICAL_ANGLES if vertical_angles is None else np.asarray(vertical_angles, dtype=np.float64)
        if len(angles) < channels:
            angles = np.interp(np.linspace(0, 1, channels), np.linspace(0, 1, len(angles)), angles)
        self.vertical_angles = angles[:channels]
        self.channels = int(channels)
        self.sweep_period = float(sweep_period)

    def decode(self, packet: bytes) -> DecodedPacket | None:
        if len(packet) < VELODYNE_BLOCK_SIZE:
            return None
        n_blocks = min(VELODYNE_BLOCKS_PER_PACKET, len(packet) // VELODYNE_BLOCK_SIZE)
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        zs: list[np.ndarray] = []
        ints: list[np.ndarray] = []
        azs: list[np.ndarray] = []
        rels: list[np.ndarray] = []
        for block in range(n_blocks):
            base = block * VELODYNE_BLOCK_SIZE
            flag = packet[base] | (packet[base + 1] << 8)
            if flag not in (0xEEFF, 0xFFEE, 0xDDFF, 0xFFDD):
                continue
            azimuth = (packet[base + 2] | (packet[base + 3] << 8)) / 100.0
            data = np.frombuffer(packet, dtype=np.uint8, count=self.channels * 3, offset=base + 4)
            records = data.reshape(self.channels, 3).astype(np.int64)
            distance = (records[:, 0] | (records[:, 1] << 8)) * 0.002
            intensity = records[:, 2]
            valid = distance > 0.0
            if not valid.any():
                continue
            el = np.radians(self.vertical_angles[valid])
            az = np.radians(azimuth)
            r = distance[valid]
            xs.append(r * np.cos(el) * np.cos(az))
            ys.append(r * np.cos(el) * np.sin(az))
            zs.append(r * np.sin(el))
            ints.append(intensity[valid])
            azs.append(np.full(valid.sum(), azimuth))
            rels.append(np.full(valid.sum(), block / max(n_blocks, 1) * self.sweep_period))
        if not xs:
            return None
        return DecodedPacket(
            xyz=np.stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)], axis=1).astype(np.float32),
            intensity=np.concatenate(ints).astype(np.float32),
            azimuth=np.concatenate(azs),
            relative_time=np.concatenate(rels),
        )


class OusterDecoder(_AzimuthWrapDetector):
    """Ouster OS-0/1/2 packets (16 channels x 16-byte measurement blocks)."""

    def __init__(
        self,
        channels: int = 64,
        blocks: int = 16,
        sweep_period: float = 0.1,
        vertical_fov_deg: float = 45.0,
    ) -> None:
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.sweep_period = float(sweep_period)
        self.vertical_angles = np.linspace(-vertical_fov_deg / 2, vertical_fov_deg / 2, self.channels)
        self.header_size = 32
        self.block_size = self.channels * 16

    def decode(self, packet: bytes) -> DecodedPacket | None:
        if len(packet) < self.header_size + self.block_size:
            return None
        timestamp: float | None = None
        if len(packet) >= self.header_size:
            ns = int.from_bytes(packet[24:32], "little")
            if ns:
                timestamp = ns / 1e9
        n_blocks = min(self.blocks, (len(packet) - self.header_size) // self.block_size)
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        zs: list[np.ndarray] = []
        ints: list[np.ndarray] = []
        azs: list[np.ndarray] = []
        rels: list[np.ndarray] = []
        for block in range(n_blocks):
            base = self.header_size + block * self.block_size
            rec = np.frombuffer(packet, dtype=np.uint8, count=self.block_size, offset=base).reshape(self.channels, 16)
            # Channel record: range uint32 [0:4] mm, reflectivity uint16
            # [4:6], signal [6:8], near-IR [8:10], azimuth [10:12] (0.01 deg).
            distance = (rec[:, 0].astype(np.uint32) | (rec[:, 1].astype(np.uint32) << 8)
                        | (rec[:, 2].astype(np.uint32) << 16) | (rec[:, 3].astype(np.uint32) << 24)) / 1000.0
            intensity = rec[:, 4].astype(np.int64) | (rec[:, 5].astype(np.int64) << 8)
            azimuth = (rec[:, 10].astype(np.int64) | (rec[:, 11].astype(np.int64) << 8)) / 100.0
            valid = distance > 0.0
            if not valid.any():
                continue
            el = np.radians(self.vertical_angles[valid])
            az = np.radians(azimuth[valid])
            r = distance[valid]
            xs.append(r * np.cos(el) * np.cos(az))
            ys.append(r * np.cos(el) * np.sin(az))
            zs.append(r * np.sin(el))
            ints.append(intensity[valid])
            azs.append(azimuth[valid])
            rels.append(np.full(valid.sum(), block / max(n_blocks, 1) * self.sweep_period))
        if not xs:
            return None
        return DecodedPacket(
            xyz=np.stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)], axis=1).astype(np.float32),
            intensity=np.concatenate(ints).astype(np.float32),
            azimuth=np.concatenate(azs),
            relative_time=np.concatenate(rels),
            timestamp=timestamp,
        )


class NumpyFrameDecoder:
    """Whole-frame datagrams: magic, timestamp, count, xyz float32, intensity float32."""

    def __init__(self, sweep_period: float = 0.1) -> None:
        self.sweep_period = float(sweep_period)

    def decode(self, packet: bytes) -> DecodedPacket | None:
        if len(packet) < FRAME_HEADER_SIZE or packet[:4] != FRAME_MAGIC:
            return None
        timestamp = float(np.frombuffer(packet, dtype="<f8", count=1, offset=4)[0])
        n = int(np.frombuffer(packet, dtype="<u4", count=1, offset=12)[0])
        expected = FRAME_HEADER_SIZE + n * 16
        if n == 0 or len(packet) < expected:
            return None
        xyz = np.frombuffer(packet, dtype="<f4", count=n * 3, offset=FRAME_HEADER_SIZE).reshape(n, 3)
        intensity = np.frombuffer(packet, dtype="<f4", count=n, offset=FRAME_HEADER_SIZE + n * 12)
        azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        return DecodedPacket(
            xyz=np.array(xyz, dtype=np.float32),
            intensity=np.array(intensity, dtype=np.float32),
            azimuth=azimuth.astype(np.float64),
            relative_time=np.zeros(n, dtype=np.float64),
            timestamp=timestamp,
        )

    def sweep_complete(self, state: dict[str, Any]) -> bool:  # noqa: ARG002 - one frame per packet
        return True


def make_decoder(name: str, sensor_model: str = "auto") -> PacketDecoder:
    """Factory used by the source config."""
    key = name.lower()
    if key == "velodyne":
        channels = 32 if "32" in sensor_model else 16
        return VelodyneDecoder(channels=channels)
    if key == "ouster":
        channels = 64 if sensor_model in {"auto", "os1-64", "os0-64"} else 32
        return OusterDecoder(channels=channels)
    if key == "frame":
        return NumpyFrameDecoder()
    raise ValueError(f"unknown udp decoder {name!r}")


class UdpScanSource:
    """Assemble sweeps from a non-blocking UDP stream.

    ``next()`` never blocks longer than its timeout and returns ``None`` when
    the stream is silent. An incomplete sweep at the end of a timeout window is
    dropped, so a truncated packet cannot leak into the map.
    """

    def __init__(
        self,
        cfg: SourceConfig | None = None,
        decoder: PacketDecoder | None = None,
        host: str | None = None,
        port: int | None = None,
        timeout_s: float | None = None,
        sock: socket.socket | None = None,
    ) -> None:
        self.cfg = cfg or SourceConfig(kind="udp")
        self.decoder = decoder or make_decoder(self.cfg.udp_decoder, self.cfg.sensor_model)
        self.host = host or self.cfg.udp_host
        self.port = int(port if port is not None else self.cfg.udp_port)
        self.timeout_s = float(timeout_s if timeout_s is not None else self.cfg.udp_timeout_s)
        self._owns_socket = sock is None
        self._sock = sock or self._open_socket()
        self._sweep: list[DecodedPacket] = []
        self._sweep_start: float | None = None
        self._sweep_start_az: float | None = None
        self._detector_state: dict[str, Any] = {}
        self._last_packet_time = 0.0
        self._sweeps = 0
        self._dropped = 0

    def _open_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.setblocking(False)
        return sock

    def _append(self, packet: DecodedPacket) -> None:
        if not self._sweep:
            self._sweep_start = packet.timestamp if packet.timestamp is not None else time.time()
            self._sweep_start_az = float(np.median(packet.azimuth)) if len(packet.azimuth) else None
        if self._sweep_start_az is not None and not isinstance(self.decoder, NumpyFrameDecoder):
            az = float(np.median(packet.azimuth)) if len(packet.azimuth) else self._sweep_start_az
            relative = ((az - self._sweep_start_az) % 360.0) / 360.0 * self.decoder.sweep_period
            packet = DecodedPacket(
                xyz=packet.xyz,
                intensity=packet.intensity,
                azimuth=packet.azimuth,
                relative_time=np.full(len(packet.xyz), relative),
                timestamp=packet.timestamp,
            )
        self._sweep.append(packet)

    def _emit(self) -> Scan:
        packets = self._sweep
        self._sweep = []
        self._sweep_start_az = None
        self._detector_state = {}
        self._sweeps += 1
        xyz = np.concatenate([p.xyz for p in packets], axis=0)
        intensity = np.concatenate([p.intensity for p in packets])
        rel = np.concatenate([p.relative_time for p in packets])
        start = self._sweep_start if self._sweep_start is not None else time.time()
        self._sweep_start = None
        return Scan(
            points=PointCloud(xyz, intensity=intensity, point_times=rel),
            timestamp=float(start),
            source="udp",
        )

    def next(self, timeout: float | None = None) -> Scan | None:
        deadline = time.monotonic() + float(self.timeout_s if timeout is None else timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self._sweep:
                    self._sweep = []
                    self._sweep_start = None
                    self._sweep_start_az = None
                    self._detector_state = {}
                    self._dropped += 1
                return None
            ready, _, _ = select.select([self._sock], [], [], min(remaining, 0.05))
            if not ready:
                continue
            try:
                data, _ = self._sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                continue
            packet = self.decoder.decode(data)
            if packet is None:
                continue
            if self._sweep and time.monotonic() - self._last_packet_time > self.timeout_s:
                self._sweep = []
                self._sweep_start = None
                self._sweep_start_az = None
                self._detector_state = {}
                self._dropped += 1
            self._last_packet_time = time.monotonic()
            self._append(packet)
            self._detector_state["azimuth"] = (
                float(np.median(packet.azimuth)) if len(packet.azimuth) else None
            )
            if self.decoder.sweep_complete(self._detector_state):
                return self._emit()

    def reset(self) -> None:
        self._sweep = []
        self._sweep_start = None
        self._sweep_start_az = None
        self._detector_state = {}

    @property
    def bound_port(self) -> int:
        return int(self._sock.getsockname()[1])

    def close(self) -> None:
        if self._owns_socket:
            self._sock.close()

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "kind": "udp",
            "host": self.host,
            "port": self.port,
            "decoder": type(self.decoder).__name__,
            "sweeps": self._sweeps,
            "dropped_sweeps": self._dropped,
        }


# --------------------------------------------------------------------- encoders
def encode_frame(cloud: PointCloud, timestamp: float = 0.0) -> bytes:
    """Encode a whole point cloud as one :class:`NumpyFrameDecoder` datagram."""
    xyz = np.ascontiguousarray(cloud.xyz, dtype="<f4")
    intensity = np.zeros(len(cloud), dtype="<f4") if cloud.intensity is None else cloud.intensity.astype("<f4")
    header = FRAME_MAGIC + np.array([timestamp], dtype="<f8").tobytes() + np.array([len(cloud)], dtype="<u4").tobytes()
    return header + xyz.tobytes() + np.ascontiguousarray(intensity).tobytes()


def _elevation_azimuth(cloud: PointCloud) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    r = np.linalg.norm(xyz, axis=1)
    elevation = np.degrees(np.arctan2(xyz[:, 2], np.maximum(np.hypot(xyz[:, 0], xyz[:, 1]), 1e-9)))
    azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360.0
    return r, elevation, azimuth


def encode_velodyne_packets(
    cloud: PointCloud,
    azimuth_bins: int = 360,
    vertical_angles: np.ndarray | None = None,
    sweep_period: float = 0.1,
    blocks_per_packet: int = 1,
) -> Iterator[bytes]:
    """Encode a cloud into Velodyne packets, one block per azimuth bin."""
    angles = VELODYNE_VERTICAL_ANGLES if vertical_angles is None else np.asarray(vertical_angles, dtype=np.float64)
    r, elevation, azimuth = _elevation_azimuth(cloud)
    intensity = np.zeros(len(cloud), dtype=np.float64) if cloud.intensity is None else cloud.intensity
    bins = np.floor(azimuth / (360.0 / max(azimuth_bins, 1))).astype(np.int64)
    blocks: list[bytes] = []
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) == 0:
            continue
        records = np.zeros((32, 3), dtype=np.uint8)
        channels = np.argmin(np.abs(elevation[idx, None] - angles[None, :]), axis=1)
        for point, channel in zip(idx, channels, strict=False):
            if records[channel, 0] or records[channel, 1]:
                continue
            distance = int(np.clip(round(r[point] / 0.002), 0, 65535))
            records[channel, 0] = distance & 0xFF
            records[channel, 1] = (distance >> 8) & 0xFF
            records[channel, 2] = int(np.clip(intensity[point], 0, 255))
        az = float(np.median(azimuth[idx]))
        az_raw = int(round(az * 100.0)) % 36000
        block = bytearray(VELODYNE_BLOCK_SIZE)
        block[0:2] = b"\xff\xee"
        block[2:4] = az_raw.to_bytes(2, "little")
        block[4:] = records.tobytes()
        blocks.append(bytes(block))
    for i in range(0, len(blocks), max(1, blocks_per_packet)):
        chunk = blocks[i : i + max(1, blocks_per_packet)]
        packet = b"".join(chunk) + b"\x00\x00\x00\x00"
        yield packet


def encode_ouster_packets(
    cloud: PointCloud,
    azimuth_bins: int = 512,
    channels: int = 64,
    timestamp: float = 0.0,
) -> Iterator[bytes]:
    """Encode a cloud into Ouster-style packets (16 blocks per packet)."""
    r, elevation, azimuth = _elevation_azimuth(cloud)
    intensity = np.zeros(len(cloud), dtype=np.float64) if cloud.intensity is None else cloud.intensity
    angles = np.linspace(-22.5, 22.5, channels)
    bins = np.floor(azimuth / (360.0 / max(azimuth_bins, 1))).astype(np.int64)
    blocks: list[bytes] = []
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) == 0:
            continue
        chosen: dict[int, int] = {}
        chans = np.argmin(np.abs(elevation[idx, None] - angles[None, :]), axis=1)
        for point, channel in zip(idx, chans, strict=False):
            chosen.setdefault(int(channel), int(point))
        rec = bytearray(channels * 16)
        az = float(np.median(azimuth[idx]))
        az_raw = int(round(az * 100.0)) % 36000
        for channel, point_index in chosen.items():
            off = channel * 16
            mm = int(np.clip(round(r[point_index] * 1000.0), 0, 2**32 - 1))
            rec[off : off + 4] = mm.to_bytes(4, "little")
            refl = int(np.clip(intensity[point_index], 0, 65535))
            rec[off + 4 : off + 6] = refl.to_bytes(2, "little")
            rec[off + 10 : off + 12] = az_raw.to_bytes(2, "little")
        blocks.append(bytes(rec))
    header = bytearray(32)
    header[24:32] = int(timestamp * 1e9).to_bytes(8, "little")
    for i in range(0, len(blocks), 16):
        chunk = blocks[i : i + 16]
        yield bytes(header) + b"".join(chunk)


def encode_packets(
    cloud: PointCloud,
    decoder: str = "velodyne",
    timestamp: float = 0.0,
    azimuth_bins: int | None = None,
) -> list[bytes]:
    """Convenience wrapper used by tests and the synthetic live feed."""
    key = decoder.lower()
    if key == "frame":
        return [encode_frame(cloud, timestamp)]
    if key == "velodyne":
        return list(encode_velodyne_packets(cloud, azimuth_bins or 360))
    if key == "ouster":
        return list(encode_ouster_packets(cloud, azimuth_bins or 512, timestamp=timestamp))
    raise ValueError(f"unknown decoder {decoder!r}")


__all__ = [
    "DecodedPacket",
    "NumpyFrameDecoder",
    "OusterDecoder",
    "PacketDecoder",
    "UdpScanSource",
    "VelodyneDecoder",
    "encode_frame",
    "encode_ouster_packets",
    "encode_packets",
    "encode_velodyne_packets",
    "make_decoder",
]
