"""Command line interface (``fovea-lidar``)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from . import __version__
from .config import AppConfig, ModelConfig, TrainConfig

app = typer.Typer(add_completion=False, help="Fovea-Lidar: foveated 2.5D semantic mapping for LiDAR.")
console = Console()


def _load(config: str | None, overrides: list[str] | None = None) -> AppConfig:
    cfg = AppConfig.load(config) if config else AppConfig()
    if overrides:
        kwargs: dict[str, Any] = {}
        for item in overrides:
            if "=" not in item:
                raise typer.BadParameter(f"override must be key=value, got {item!r}")
            key, raw = item.split("=", 1)
            try:
                value: Any = json.loads(raw)
            except json.JSONDecodeError:
                value = raw
            kwargs[key] = value
        cfg = cfg.replace(**kwargs)
    return cfg


def _checkpoint_arch(path: str) -> str:
    """Architecture recorded inside a checkpoint payload."""
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # pragma: no cover - torch missing or unreadable file
        return "pointnet"
    return str(payload.get("arch", "pointnet"))


def _model_overrides(checkpoint: str | None, arch: str | None, device: str | None) -> dict[str, Any]:
    """A checkpoint carries its own architecture, so ``--checkpoint`` is enough."""
    overrides: dict[str, Any] = {}
    if checkpoint:
        overrides["model.checkpoint"] = checkpoint
        overrides["model.arch"] = arch or _checkpoint_arch(checkpoint)
    elif arch:
        overrides["model.arch"] = arch
    if device:
        overrides["model.device"] = device
    return overrides


@app.command()
def info(config: str | None = typer.Option(None, help="YAML config file")) -> None:
    """Print the foveation schedule and pipeline configuration."""
    cfg = _load(config)
    fov = cfg.foveation
    console.print(f"[bold]Fovea-Lidar[/bold] v{__version__}")
    console.print(f"range {fov.max_range:g} m, {len(fov.cell_sizes)} rings, model={cfg.model.arch}")
    for row in fov.describe():
        console.print(
            f"  ring {row['cell_size_m'] * 100:>5.1f} cm  "
            f"{row['inner_radius_m']:>5.1f} - {row['outer_radius_m']:>6.1f} m"
        )
    console.print(cfg.to_yaml())


@app.command()
def demo(
    config: str | None = typer.Option(None),
    frames: int = typer.Option(40, help="number of sweeps to process"),
    out: str = typer.Option("artifacts/demo", help="output directory"),
    report: bool = typer.Option(True, help="write a multi-panel report image"),
    save_replay: bool = typer.Option(False, help="also write a replay .npz"),
) -> None:
    """Run a headless demo and write images / metrics to ``out``."""
    from .io.replay import ReplayWriter
    from .pipeline import FoveaPipeline
    from .sim.sources import make_source
    from .viz.render import RenderStyle, save_png
    from .viz.report import compose_report

    cfg = _load(config)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = FoveaPipeline(cfg)
    source = make_source(cfg.source)
    writer = ReplayWriter() if save_replay else None

    frames_out = 0
    result = None
    t0 = time.perf_counter()
    for i in range(frames):
        scan = source.next()
        if scan is None:
            break
        result = pipe.process(scan)
        if writer is not None:
            writer.append(scan)
        frames_out += 1
        if (i + 1) % max(1, frames // 5) == 0:
            console.print(
                f"frame {i + 1}/{frames}  {result.stats['frame_ms']:.1f} ms  "
                f"{result.stats['fps']:.1f} fps  cells {result.snapshot.n_cells}"
            )
    if result is None:
        console.print("[red]no frames produced[/red]")
        raise typer.Exit(1)
    elapsed = time.perf_counter() - t0
    from .viz.render import render_map

    image = render_map(
        result.snapshot,
        RenderStyle(extent=min(cfg.dashboard.extent, 60.0), ego_xy=tuple(result.stats["ego_local"])),
        tuple(cfg.foveation.radii),
    )
    save_png(image, str(out_dir / "map_semantic.png"))
    if report:
        compose_report(
            result.snapshot,
            out_dir / "report.png",
            stats=result.stats,
            extent=min(cfg.dashboard.extent, 60.0),
            foveation_radii=tuple(cfg.foveation.radii),
        )
    if writer is not None:
        writer.save(out_dir / "replay.npz")
    summary = {
        "frames": frames_out,
        "wall_seconds": round(elapsed, 2),
        "latency": pipe.profiler.summary(),
        "map": pipe.map.stats(),
        "accuracy": result.evaluate() if result.gt_labels is not None else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(
        f"[green]done[/green] {frames_out} frames in {elapsed:.1f}s  "
        f"({frames_out / elapsed:.1f} fps end-to-end incl. simulation)"
    )
    console.print(f"artefacts in {out_dir}")


@app.command()
def serve(
    config: str | None = typer.Option(None),
    host: str = typer.Option("0.0.0.0"),
    port: int = typer.Option(8000),
    source: str | None = typer.Option(None, help="synthetic | carla | replay | file"),
    path: str | None = typer.Option(None, help="path for replay / file sources"),
    device: str | None = typer.Option(None, help="cpu or cuda"),
    checkpoint: str | None = typer.Option(None, help="model checkpoint to load"),
) -> None:
    """Start the real-time dashboard."""
    cfg = _load(config)
    overrides: dict[str, Any] = {}
    if source:
        overrides["source.kind"] = source
    if path:
        overrides["source.path"] = path
    if device:
        overrides["model.device"] = device
    if checkpoint:
        overrides["model.checkpoint"] = checkpoint
        overrides["model.arch"] = _checkpoint_arch(checkpoint)
    if overrides:
        cfg = cfg.replace(**overrides)
    from .viz.dashboard import run

    console.print(f"[bold]Fovea-Lidar[/bold] dashboard on http://{host}:{port}")
    run(host=host, port=port, config=cfg)


@app.command()
def map(
    input: str = typer.Option(..., "--input", "-i", help="point cloud (.npz/.ply/.bin/.npy)"),
    out: str = typer.Option("artifacts/map.png", help="output PNG"),
    config: str | None = typer.Option(None),
    mode: str = typer.Option("semantic"),
    extent: float = typer.Option(100.0),
) -> None:
    """Map a single point cloud file and save a rendered image."""
    from .io.cloud import load_cloud, save_cloud
    from .pipeline import FoveaPipeline
    from .types import Scan
    from .viz.render import RenderStyle, render_map, save_png

    cfg = _load(config)
    cloud = load_cloud(input)
    pipe = FoveaPipeline(cfg)
    result = pipe.process(Scan(points=cloud, source="file"))
    image = render_map(result.snapshot, RenderStyle(mode=mode, extent=extent), tuple(cfg.foveation.radii))
    save_png(image, out)
    npz_out = Path(out).with_suffix(".npz")
    save_cloud(npz_out, cloud)
    pipe.map.to_npz(str(Path(out).with_suffix(".map.npz")))
    console.print(f"cells={result.snapshot.n_cells} -> {out}")


@app.command()
def train(
    config: str | None = typer.Option(None, help="YAML config with a train: section"),
    train_config: str | None = typer.Option(None, help="YAML file with training hyper-parameters"),
    arch: str = typer.Option("pointnet", help="pointnet | pointnet2 | sparseconv"),
    epochs: int | None = typer.Option(None),
    frames: int | None = typer.Option(None),
    out: str = typer.Option("artifacts/checkpoints"),
    device: str | None = typer.Option(None),
) -> None:
    """Train a segmentation model on the synthetic city."""
    from .model.engine import train_model

    app_cfg = _load(config)
    raw: dict[str, Any] = {}
    if train_config:
        import yaml

        raw = yaml.safe_load(Path(train_config).read_text(encoding="utf-8")) or {}
        raw = raw.get("train", raw)
    if epochs is not None:
        raw["epochs"] = epochs
    if frames is not None:
        raw["frames"] = frames
    if out:
        raw["out"] = out
    tcfg = TrainConfig(**{k: v for k, v in raw.items() if hasattr(TrainConfig, k)})
    mcfg = ModelConfig(
        arch=arch,
        num_classes=app_cfg.model.num_classes,
        hidden=app_cfg.model.hidden,
        voxel_size=app_cfg.model.voxel_size,
        device=device or app_cfg.model.device,
    )
    result = train_model(tcfg, mcfg, out_dir=out, log=lambda s: console.print(s), device=device)
    console.print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


@app.command()
def evaluate(
    config: str | None = typer.Option(None),
    frames: int = typer.Option(60),
    checkpoint: str | None = typer.Option(None, help="checkpoint; its architecture is used"),
    arch: str | None = typer.Option(None, help="classical | pointnet | pointnet2 | sparseconv"),
    out: str = typer.Option("artifacts/eval.json"),
    device: str | None = typer.Option(None),
) -> None:
    """Evaluate a segmenter + the resulting map on labelled sweeps."""
    from .benchmarks import run_segmentation_eval

    cfg = _load(config).replace(**_model_overrides(checkpoint, arch, device))
    report = run_segmentation_eval(cfg, frames=frames)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"accuracy {report['segmentation']['accuracy']:.3f}  mIoU {report['segmentation']['miou']:.3f}")
    console.print(f"report -> {out}")


@app.command()
def benchmark(
    config: str | None = typer.Option(None),
    frames: int = typer.Option(60),
    out: str = typer.Option("benchmarks"),
    arch: str | None = typer.Option(None, help="classical | pointnet | pointnet2 | sparseconv"),
    checkpoint: str | None = typer.Option(None, help="checkpoint; its architecture is used"),
    device: str | None = typer.Option(None),
) -> None:
    """Run the latency / memory / accuracy benchmark and write JSON + Markdown."""
    from .benchmarks import run_benchmark

    cfg = _load(config).replace(**_model_overrides(checkpoint, arch, device))
    report = run_benchmark(cfg, frames=frames, out_dir=out)
    console.print(f"latency p50 {report['latency']['total']['p50_ms']:.1f} ms  "
                  f"({report['latency']['total']['fps_mean']:.1f} fps)")
    console.print(f"wrote {Path(out) / 'results.json'} and {Path(out) / 'RESULTS.md'}")


@app.command()
def carla(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(2000),
    dashboard_port: int = typer.Option(8000),
) -> None:
    """Stream a live CARLA sensor into the dashboard."""
    from .sim.carla import carla_status

    status = carla_status()
    if not status["installed"]:
        console.print("[red]CARLA python client not installed.[/red] pip install carla")
        raise typer.Exit(1)
    cfg = AppConfig().replace(
        **{"source.kind": "carla", "source.carla_host": host, "source.carla_port": port}
    )
    from .viz.dashboard import run

    run(host="0.0.0.0", port=dashboard_port, config=cfg)


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
