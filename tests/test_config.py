from __future__ import annotations

import pytest

from fovea_lidar.config import AppConfig, FoveationConfig, MapConfig, ModelConfig, SourceConfig, TrainConfig


def test_defaults_roundtrip():
    cfg = AppConfig()
    again = AppConfig.from_dict(cfg.to_dict())
    assert again == cfg


def test_yaml_roundtrip(tmp_path):
    cfg = AppConfig()
    path = tmp_path / "c.yaml"
    cfg.save(path)
    assert AppConfig.load(path) == cfg


def test_replace_dotted_paths():
    cfg = AppConfig().replace(**{"model.device": "cpu", "dashboard.fps": 30.0})
    assert cfg.model.device == "cpu"
    assert cfg.dashboard.fps == 30.0
    with pytest.raises(KeyError):
        AppConfig().replace(**{"model.nope": 1})


def test_unknown_keys_rejected():
    with pytest.raises(ValueError):
        AppConfig.from_dict({"model": {"bogus": 1}})


def test_type_coercion_from_yaml_like_values():
    cfg = AppConfig.from_dict(
        {"foveation": {"cell_sizes": ["0.05", "0.1", "0.5"], "radii": [10, 50, 100]}, "source": {"beams": "16"}}
    )
    assert cfg.foveation.cell_sizes == (0.05, 0.1, 0.5)
    assert cfg.foveation.max_range == 100.0
    assert cfg.source.beams == 16


def test_effective_max_range():
    assert AppConfig().effective_max_range == 100.0
    assert AppConfig.from_dict({"pipeline": {"max_range": 40.0}}).effective_max_range == 40.0


def test_config_validation_errors():
    with pytest.raises(ValueError):
        ModelConfig(arch="transformer")
    with pytest.raises(ValueError):
        SourceConfig(kind="magic")
    with pytest.raises(ValueError):
        SourceConfig(beams=0)
    with pytest.raises(ValueError):
        TrainConfig(epochs=0)
    with pytest.raises(ValueError):
        MapConfig(max_cell_age=0)
    with pytest.raises(ValueError):
        FoveationConfig(cell_sizes=(0.1, 0.05), radii=(10.0, 100.0))


def test_shipped_configs_load():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs"
    for name in ("default.yaml", "fast.yaml"):
        cfg = AppConfig.load(root / name)
        assert cfg.foveation.max_range > 0
