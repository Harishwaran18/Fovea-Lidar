from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import AppConfig
from fovea_lidar.pipeline import FoveaPipeline
from fovea_lidar.sim.sources import SyntheticSource
from fovea_lidar.viz.render import MODES, RenderStyle, colormap, encode_png, render_map


@pytest.fixture(scope="module")
def snapshot():
    cfg = AppConfig().replace(**{"source.beams": 16, "source.azimuth_bins": 128})
    pipe = FoveaPipeline(cfg)
    source = SyntheticSource(cfg.source)
    for _ in range(3):
        result = pipe.process(source.next())
    return result.snapshot, cfg


@pytest.mark.parametrize("mode", MODES)
def test_modes_render(snapshot, mode):
    snap, cfg = snapshot
    style = RenderStyle(width=192, height=192, extent=60.0, mode=mode)
    img = render_map(snap, style, tuple(cfg.foveation.radii))
    assert img.shape == (192, 192, 3)
    assert img.dtype == np.uint8
    assert img.mean() > 10.0


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        RenderStyle(mode="nope")


def test_empty_snapshot_renders_background():
    from fovea_lidar.grid.elevation import ElevationMap

    snap = ElevationMap().snapshot()
    img = render_map(snap, RenderStyle(width=64, height=64, extent=20.0, show_ego=False, show_rings=False))
    assert img.shape == (64, 64, 3)
    assert img.max() < 60


def test_png_encoding(snapshot):
    snap, _ = snapshot
    png = encode_png(render_map(snap, RenderStyle(width=64, height=64)))
    assert png.startswith(b"\x89PNG")
    assert len(png) > 100


def test_colormap_bounds():
    values = np.linspace(-1, 2, 10)
    out = colormap(values, "turbo")
    assert out.shape == (10, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert not np.allclose(out[0], out[-1])


def test_ego_marker_present(snapshot):
    snap, _ = snapshot
    style = RenderStyle(width=128, height=128, extent=40.0, show_rings=False, show_scale_bar=False)
    with_marker = render_map(snap, style)
    without = render_map(snap, RenderStyle(width=128, height=128, extent=40.0, show_rings=False,
                                           show_scale_bar=False, show_ego=False))
    assert not np.array_equal(with_marker, without)
