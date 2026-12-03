"""Uniform scan-source interface (synthetic world, replay, single file, CARLA)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..config import SourceConfig
from ..io.cloud import load_cloud
from ..io.replay import ReplayReader
from ..types import PointCloud, Scan
from .synthetic import CityConfig, SyntheticWorld


@runtime_checkable
class ScanSource(Protocol):
    """Anything that can produce sweeps in order."""

    def next(self) -> Scan | None: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...

    @property
    def metadata(self) -> dict[str, Any]: ...


class SyntheticSource:
    """Built-in ray-cast city (see :mod:`fovea_lidar.sim.synthetic`)."""

    def __init__(self, cfg: SourceConfig | None = None, city: CityConfig | None = None) -> None:
        self.cfg = cfg or SourceConfig()
        if city is None:
            city = CityConfig(
                seed=self.cfg.seed,
                beams=self.cfg.beams,
                azimuth_bins=self.cfg.azimuth_bins,
                noise_std=self.cfg.noise_std,
                dropout=self.cfg.dropout,
                max_range=self.cfg.max_range if hasattr(self.cfg, "max_range") else 100.0,
            )
        self.world = SyntheticWorld(city)
        self._count = 0

    def next(self) -> Scan | None:
        if self.cfg.frames and self._count >= self.cfg.frames:
            return None
        scan = self.world.step(self.cfg.dt)
        self._count += 1
        return scan

    def reset(self) -> None:
        self.world = SyntheticWorld(self.world.cfg)
        self._count = 0

    def close(self) -> None:
        return None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "kind": "synthetic",
            "scenario": self.cfg.scenario,
            "beams": self.cfg.beams,
            "azimuth_bins": self.cfg.azimuth_bins,
            "max_range": self.world.cfg.max_range,
            "objects": self.world.object_count(),
        }


class ReplaySource:
    """Replay a recorded ``.npz`` sweep sequence."""

    def __init__(self, path: str | Path, loop: bool = True) -> None:
        self.reader = ReplayReader(path)
        self.loop = loop
        self.path = str(path)

    def next(self) -> Scan | None:
        scan = self.reader.next()
        if scan is None and self.loop:
            self.reader.reset()
            scan = self.reader.next()
        return scan

    def reset(self) -> None:
        self.reader.reset()

    def close(self) -> None:
        return None

    @property
    def metadata(self) -> dict[str, Any]:
        return {"kind": "replay", "path": self.path, "frames": len(self.reader)}


class FileSource:
    """A single point cloud file, replayed as one static sweep."""

    def __init__(self, path: str | Path) -> None:
        self.cloud: PointCloud = load_cloud(path)
        self.path = str(path)
        self._done = False

    def next(self) -> Scan | None:
        if self._done:
            return None
        self._done = True
        return Scan(points=self.cloud, timestamp=0.0, source="file")

    def reset(self) -> None:
        self._done = False

    def close(self) -> None:
        return None

    @property
    def metadata(self) -> dict[str, Any]:
        return {"kind": "file", "path": self.path, "points": self.cloud.n}


def make_source(cfg: SourceConfig) -> ScanSource:
    """Instantiate the configured source, with actionable error messages."""
    if cfg.kind == "synthetic":
        return SyntheticSource(cfg)
    if cfg.kind == "replay":
        if not cfg.path:
            raise ValueError("source.path is required for a replay source")
        return ReplaySource(cfg.path)
    if cfg.kind == "file":
        if not cfg.path:
            raise ValueError("source.path is required for a file source")
        return FileSource(cfg.path)
    if cfg.kind == "carla":
        from .carla import CarlaSource

        return CarlaSource(cfg)
    if cfg.kind in {"udp", "frame"}:
        from ..io.live import UdpScanSource, make_decoder

        decoder_name = "frame" if cfg.kind == "frame" else cfg.udp_decoder
        return UdpScanSource(cfg, decoder=make_decoder(decoder_name, cfg.sensor_model))
    if cfg.kind == "ros2":
        from ..runtime.ros2_node import Ros2Source

        return Ros2Source(cfg)
    raise ValueError(f"unknown source kind {cfg.kind!r}")


__all__ = ["FileSource", "ReplaySource", "ScanSource", "SyntheticSource", "make_source"]
