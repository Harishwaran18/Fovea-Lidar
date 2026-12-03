"""Typed configuration objects with YAML / JSON (de)serialisation.

Every knob of the pipeline lives here so that experiments are reproducible and
the dashboard, CLI and library share one schema.
"""

from __future__ import annotations

import dataclasses
import json
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import numpy as np
import yaml

from .labels import NUM_CLASSES


def _coerce(tp: Any, value: Any) -> Any:
    """Convert a raw YAML/JSON value into the annotated type ``tp``."""
    if value is None or tp is Any:
        return value
    origin = get_origin(tp)
    if origin in (types.UnionType, Union):
        options = [a for a in get_args(tp) if a is not type(None)]
        return _coerce(options[0], value) if options else value
    if origin is tuple:
        targs = get_args(tp)
        if targs and targs[-1] is Ellipsis:
            return tuple(_coerce(targs[0], v) for v in value)
        if targs:
            return tuple(_coerce(a, v) for a, v in zip(targs, value, strict=False))
        return tuple(value)
    if origin is list:
        largs = get_args(tp)
        return [_coerce(largs[0], v) for v in value] if largs else list(value)
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return _from_dict(tp, value)
    if tp is bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if tp is int:
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return str(value)
    return value


def _from_dict(cls: type, data: Any) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ValueError(f"unknown configuration key(s) for {cls.__name__}: {unknown}")
    hints = get_type_hints(cls)
    kwargs = {name: _coerce(hints[name], raw) for name, raw in data.items()}
    return cls(**kwargs)


def _to_plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


@dataclass(frozen=True)
class FoveationConfig:
    """Radial level-of-detail schedule of the 2.5D grid.

    ``cell_sizes[i]`` is the cell edge length used between ``radii[i-1]`` and
    ``radii[i]`` (``radii[-1]`` = 0). Every cell size must divide the next one so
    that the levels are *nested*: a coarse cell is exactly tiled by finer cells,
    which is what guarantees gap-free, overlap-free projection.
    """

    cell_sizes: tuple[float, ...] = (0.05, 0.10, 0.50)
    radii: tuple[float, ...] = (10.0, 50.0, 100.0)

    def __post_init__(self) -> None:
        sizes, radii = self.cell_sizes, self.radii
        if not sizes or len(sizes) != len(radii):
            raise ValueError("cell_sizes and radii must be non-empty and of equal length")
        if any(s <= 0 for s in sizes):
            raise ValueError("cell sizes must be positive")
        if any(r <= 0 for r in radii):
            raise ValueError("radii must be positive")
        if any(b <= a for a, b in zip(radii, radii[1:], strict=False)):
            raise ValueError(f"radii must be strictly increasing, got {radii}")
        if any(b <= a for a, b in zip(sizes, sizes[1:], strict=False)):
            raise ValueError(f"cell sizes must be strictly increasing, got {sizes}")
        for fine, coarse in zip(sizes, sizes[1:], strict=False):
            ratio = coarse / fine
            if abs(ratio - round(ratio)) > 1e-6:
                raise ValueError(
                    f"cell sizes must be nested (each a multiple of the previous), got {fine} -> {coarse}"
                )

    @property
    def max_range(self) -> float:
        return float(self.radii[-1])

    @property
    def finest(self) -> float:
        return float(self.cell_sizes[0])

    @property
    def coarsest(self) -> float:
        return float(self.cell_sizes[-1])

    def describe(self) -> list[dict[str, float]]:
        out = []
        inner = 0.0
        for size, outer in zip(self.cell_sizes, self.radii, strict=True):
            out.append({"cell_size_m": size, "inner_radius_m": inner, "outer_radius_m": outer})
            inner = outer
        return out


@dataclass(frozen=True)
class MapConfig:
    """Temporal 2.5D elevation-map behaviour.

    The per-frame constants remain the fallback for sources without
    timestamps. When timestamps are present and ``time_based_decay`` is on,
    they are rescaled by ``dt / reference_dt`` so a 10 Hz and a 20 Hz recording
    of the same drive produce the same map.
    """

    ground_resolution: float = 1.0
    ground_percentile: float = 5.0
    ground_smoothing: int = 2
    ground_ema: float = 0.35
    obstacle_height: float = 0.20
    tall_obstacle_height: float = 1.20
    max_slope_deg: float = 20.0
    height_ema: float = 0.5
    class_ema: float = 0.45
    dynamic_decay: float = 0.85
    max_cell_age: int = 40
    confidence_threshold: float = 0.30
    max_height: float = 6.0
    min_height: float = -3.0
    recenter_distance: float = 2.5
    reference_dt: float = 0.1
    dynamic_decay_per_s: float | None = None
    max_cell_age_s: float | None = None
    time_based_decay: bool = True

    def __post_init__(self) -> None:
        if self.ground_resolution <= 0:
            raise ValueError("ground_resolution must be positive")
        if not 0.0 <= self.ground_ema <= 1.0:
            raise ValueError("ground_ema must be in [0, 1]")
        if self.max_height <= self.min_height:
            raise ValueError("max_height must exceed min_height")
        if self.max_cell_age < 1:
            raise ValueError("max_cell_age must be >= 1")
        if self.reference_dt <= 0:
            raise ValueError("reference_dt must be positive")
        if self.dynamic_decay_per_s is not None and not 0.0 < self.dynamic_decay_per_s <= 1.0:
            raise ValueError("dynamic_decay_per_s must be in (0, 1]")
        if self.max_cell_age_s is not None and self.max_cell_age_s <= 0:
            raise ValueError("max_cell_age_s must be positive")


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "pointnet"
    num_classes: int = NUM_CLASSES
    in_features: int = 4
    hidden: int = 64
    checkpoint: str | None = None
    device: str = "auto"
    max_points: int = 65536
    voxel_size: float = 0.10
    onnx_provider: str = "auto"

    def __post_init__(self) -> None:
        allowed = {"pointnet", "pointnet2", "sparseconv", "classical", "onnx"}
        if self.arch not in allowed:
            raise ValueError(f"arch must be one of {sorted(allowed)}, got {self.arch!r}")


@dataclass(frozen=True)
class ExtrinsicConfig:
    """Rigid transform from the LiDAR frame to the vehicle base frame."""

    lidar_to_base_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lidar_to_base_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def as_matrix(self) -> np.ndarray:
        """4x4 homogeneous ``base <- lidar`` transform."""
        roll, pitch, yaw = (np.radians(v) for v in self.lidar_to_base_rpy_deg)
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rz @ ry @ rx
        pose[:3, 3] = np.asarray(self.lidar_to_base_xyz, dtype=np.float64)
        return pose


@dataclass(frozen=True)
class PipelineConfig:
    max_range: float | None = None
    max_points: int = 120_000
    use_ego_motion: bool = True
    keep_probabilities: bool = False
    warmup_frames: int = 2
    queue_size: int = 4
    drop_oldest: bool = True
    target_hz: float = 10.0
    max_latency_ms: float = 100.0
    deskew: bool = False
    time_based_decay: bool = True
    validate_scans: bool = True
    min_points: int = 0
    fallback_to_classical: bool = True
    probe_segmenter: bool = True

    def __post_init__(self) -> None:
        if self.queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        if self.target_hz <= 0:
            raise ValueError("target_hz must be positive")
        if self.max_latency_ms <= 0:
            raise ValueError("max_latency_ms must be positive")
        if self.min_points < 0:
            raise ValueError("min_points must be >= 0")


@dataclass(frozen=True)
class OutputConfig:
    """Machine-readable map publication."""

    publish: bool = False
    transport: str = "udp"
    format: str = "npz"
    rate_hz: float = 5.0
    host: str = "127.0.0.1"
    port: int = 7600
    topic: str = "/fovea/map"

    def __post_init__(self) -> None:
        if self.transport not in {"udp", "zmq", "ros2"}:
            raise ValueError("output.transport must be 'udp', 'zmq' or 'ros2'")
        if self.format not in {"npz", "msgpack"}:
            raise ValueError("output.format must be 'npz' or 'msgpack'")
        if self.rate_hz <= 0:
            raise ValueError("output.rate_hz must be positive")


@dataclass(frozen=True)
class DashboardConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    fps: float = 15.0
    width: int = 900
    height: int = 900
    extent: float = 100.0
    mode: str = "semantic"
    show_rings: bool = True
    max_frames: int = 0
    autostart: bool = True

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.width < 64 or self.height < 64:
            raise ValueError("dashboard resolution is too small")


@dataclass(frozen=True)
class SourceConfig:
    """Where scans come from: synthetic world, CARLA, replay, file or live UDP."""

    kind: str = "synthetic"
    seed: int = 7
    scenario: str = "urban"
    frames: int = 0
    dt: float = 0.1
    path: str | None = None
    carla_host: str = "127.0.0.1"
    carla_port: int = 2000
    carla_role: str = "hero"
    carla_timeout: float = 10.0
    beams: int = 32
    azimuth_bins: int = 1024
    noise_std: float = 0.02
    dropout: float = 0.02
    udp_host: str = "0.0.0.0"
    udp_port: int = 7502
    udp_decoder: str = "velodyne"
    sensor_model: str = "auto"
    topic: str = "/lidar/points"
    pose_topic: str = "/odometry"
    max_scan_age_s: float = 0.5
    sensor_timeout_s: float = 2.0
    udp_timeout_s: float = 1.0

    def __post_init__(self) -> None:
        allowed = {"synthetic", "carla", "replay", "file", "udp", "frame", "ros2"}
        if self.kind not in allowed:
            raise ValueError(f"source.kind must be one of {sorted(allowed)}, got {self.kind!r}")
        if self.beams < 1 or self.azimuth_bins < 8:
            raise ValueError("beams must be >= 1 and azimuth_bins >= 8")
        if self.udp_decoder not in {"velodyne", "ouster", "frame"}:
            raise ValueError("source.udp_decoder must be 'velodyne', 'ouster' or 'frame'")
        if not 0 < self.udp_port < 65536:
            raise ValueError("source.udp_port must be a valid port")
        if self.max_scan_age_s <= 0 or self.sensor_timeout_s <= 0 or self.udp_timeout_s <= 0:
            raise ValueError("source timeouts must be positive")


@dataclass(frozen=True)
class TrainConfig:
    frames: int = 480
    val_frames: int = 96
    epochs: int = 12
    batch_size: int = 4
    lr: float = 2e-3
    weight_decay: float = 1e-4
    max_points: int = 24576
    val_every: int = 2
    seed: int = 7
    num_workers: int = 0
    out: str = "artifacts/checkpoints"
    scenario: str = "urban"
    augment: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.frames < 1:
            raise ValueError("epochs and frames must be >= 1")


@dataclass(frozen=True)
class AppConfig:
    """Root configuration object."""

    foveation: FoveationConfig = field(default_factory=FoveationConfig)
    map: MapConfig = field(default_factory=MapConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    extrinsic: ExtrinsicConfig = field(default_factory=ExtrinsicConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 7

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AppConfig:
        return _from_dict(cls, data or {})

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml(), encoding="utf-8")

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def replace(self, **overrides: Any) -> AppConfig:
        """Return a copy with dotted-path overrides, e.g. ``model.device='cpu'``."""
        data = self.to_dict()
        for dotted, value in overrides.items():
            node = data
            parts = dotted.split(".")
            for part in parts[:-1]:
                node = node[part]
            if parts[-1] not in node:
                raise KeyError(f"unknown configuration key {dotted!r}")
            node[parts[-1]] = value
        return AppConfig.from_dict(data)

    @property
    def effective_max_range(self) -> float:
        return float(self.pipeline.max_range or self.foveation.max_range)


def load_config(path: str | Path | None = None) -> AppConfig:
    return AppConfig.load(path) if path else AppConfig()


def dump_config(cfg: AppConfig) -> str:
    return cfg.to_yaml()


__all__ = [
    "AppConfig",
    "DashboardConfig",
    "ExtrinsicConfig",
    "FoveationConfig",
    "MapConfig",
    "ModelConfig",
    "OutputConfig",
    "PipelineConfig",
    "SourceConfig",
    "TrainConfig",
    "dump_config",
    "load_config",
]
