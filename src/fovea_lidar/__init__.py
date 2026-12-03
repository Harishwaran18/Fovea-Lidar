"""Fovea-Lidar: foveated 2.5D semantic mapping from LiDAR point clouds.

The public surface is intentionally small; import the pieces you need::

    from fovea_lidar import FoveaPipeline, AppConfig, PointCloud

    cfg = AppConfig.load("configs/default.yaml")
    pipe = FoveaPipeline(cfg)
    result = pipe.process(scan)

Heavy submodules (torch models, the web dashboard) are imported lazily so that
the grid engine stays usable in minimal environments.
"""

from __future__ import annotations

from importlib import import_module

from .labels import NUM_CLASSES, Label, palette_rgb

__version__ = "1.0.0"

_EXPORTS = {
    "AppConfig": "config",
    "DashboardConfig": "config",
    "FoveationConfig": "config",
    "MapConfig": "config",
    "ModelConfig": "config",
    "PipelineConfig": "config",
    "SourceConfig": "config",
    "TrainConfig": "config",
    "PointCloud": "types",
    "Scan": "types",
    "FoveaPipeline": "pipeline",
    "FrameResult": "pipeline",
    "ElevationMap": "grid.elevation",
    "FoveationLevels": "grid.foveation",
}

__all__ = [
    "AppConfig",
    "DashboardConfig",
    "ElevationMap",
    "FoveaPipeline",
    "FoveationConfig",
    "FoveationLevels",
    "FrameResult",
    "Label",
    "MapConfig",
    "ModelConfig",
    "NUM_CLASSES",
    "PipelineConfig",
    "PointCloud",
    "Scan",
    "SourceConfig",
    "TrainConfig",
    "__version__",
    "palette_rgb",
]


def __getattr__(name: str) -> object:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
