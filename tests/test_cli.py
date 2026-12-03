from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fovea_lidar.cli import app

runner = CliRunner()


def test_info_command():
    from pathlib import Path

    cfg = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    result = runner.invoke(app, ["info", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "5.0 cm" in result.output
    assert "Fovea-Lidar" in result.output


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("demo", "serve", "train", "benchmark", "evaluate", "carla", "map"):
        assert command in result.output


def test_checkpoint_implies_its_architecture(tmp_path):
    pytest.importorskip("torch")
    from fovea_lidar.cli import _model_overrides
    from fovea_lidar.config import ModelConfig
    from fovea_lidar.model.factory import build_model, save_checkpoint

    cfg = ModelConfig(arch="pointnet", hidden=8)
    path = save_checkpoint(tmp_path / "model.pt", build_model(cfg), cfg)

    assert _model_overrides(str(path), None, None)["model.arch"] == "pointnet"
    assert _model_overrides(str(path), "sparseconv", None)["model.arch"] == "sparseconv"
    assert _model_overrides(None, None, None) == {}
    assert _model_overrides(None, "classical", "cpu") == {"model.arch": "classical", "model.device": "cpu"}
