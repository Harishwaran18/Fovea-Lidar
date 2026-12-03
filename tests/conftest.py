"""Shared fixtures: tiny worlds and configs so the suite stays fast."""

from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import AppConfig, SourceConfig
from fovea_lidar.sim.synthetic import CityConfig, SyntheticWorld


@pytest.fixture(scope="session")
def fast_app_config() -> AppConfig:
    return AppConfig().replace(
        **{
            "source.beams": 16,
            "source.azimuth_bins": 256,
            "dashboard.width": 256,
            "dashboard.height": 256,
            "dashboard.extent": 60.0,
            "model.arch": "classical",
        }
    )


@pytest.fixture(scope="session")
def world() -> SyntheticWorld:
    return SyntheticWorld(CityConfig(beams=16, azimuth_bins=256, seed=3))


@pytest.fixture()
def scan(world: SyntheticWorld):
    return world.step(0.1)


@pytest.fixture()
def cloud(scan):
    return scan.points


@pytest.fixture()
def source_config() -> SourceConfig:
    return SourceConfig(beams=16, azimuth_bins=256, seed=5)


def make_ground_cloud(n: int = 20000, seed: int = 0):
    from fovea_lidar.labels import Label
    from fovea_lidar.types import PointCloud

    rng = np.random.default_rng(seed)
    xy = rng.uniform(-60, 60, size=(n, 2))
    z = rng.normal(0, 0.01, n)
    labels = np.full(n, int(Label.ROAD), np.uint8)
    tall = (np.abs(xy[:, 0] - 12) < 4) & (np.abs(xy[:, 1] - 8) < 4)
    z[tall] = rng.uniform(0, 6, tall.sum())
    labels[tall] = int(Label.BUILDING)
    pole = (np.abs(xy[:, 0] + 5) < 0.2) & (np.abs(xy[:, 1] - 3) < 0.2)
    z[pole] = rng.uniform(0, 4, pole.sum())
    labels[pole] = int(Label.POLE)
    return PointCloud(np.c_[xy, z].astype(np.float32), intensity=rng.random(n).astype(np.float32)), labels
