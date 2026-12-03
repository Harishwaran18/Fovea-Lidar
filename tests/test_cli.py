from __future__ import annotations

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
