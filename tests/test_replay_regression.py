from __future__ import annotations

import json
from pathlib import Path

import pytest

from fovea_lidar.config import AppConfig
from fovea_lidar.io.replay import ReplaySource
from fovea_lidar.pipeline import FoveaPipeline

DATA = Path(__file__).parent / "data"


def test_replay_clip_matches_golden() -> None:
    cfg = AppConfig.load(Path(__file__).parents[1] / "configs" / "fast.yaml").replace(
        **{"pipeline.warmup_frames": 0, "pipeline.probe_segmenter": False}
    )
    golden = json.loads((DATA / "drive_clip.json").read_text())
    pipe = FoveaPipeline(cfg)
    source = ReplaySource(DATA / "drive_clip.npz")
    frames = 0
    result = None
    while (scan := source.next()) is not None:
        result = pipe.process(scan)
        frames += 1
    assert result is not None
    stats = result.snapshot.stats
    assert frames == golden["frames"]
    assert result.snapshot.n_cells == pytest.approx(golden["n_cells"], rel=0.01)
    assert stats["cells_per_level"] == pytest.approx(golden["cells_per_level"], rel=0.01)
    assert stats["mean_confidence"] == pytest.approx(golden["mean_confidence"], abs=0.02)
    assert stats["obstacle_cells"] == pytest.approx(golden["obstacle_cells"], rel=0.02)
    assert stats["drivable_cells"] == pytest.approx(golden["drivable_cells"], rel=0.02)
