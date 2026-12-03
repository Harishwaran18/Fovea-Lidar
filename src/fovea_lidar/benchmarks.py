"""Benchmark and evaluation harness.

Produces the numbers quoted in ``docs/BENCHMARKS.md``: per-stage latency,
end-to-end throughput, map memory vs uniform baselines, point-wise segmentation
quality (overall, per class and per range band) and map-level error against the
simulator's ground-truth 2.5D field.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import AppConfig
from .labels import NAMES
from .metrics import ConfusionMatrix, LatencyProfiler, compare_with_ground_truth, memory_report
from .pipeline import FoveaPipeline
from .sim.sources import make_source


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": __import__("os").cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
    except ImportError:  # pragma: no cover
        info["torch"] = None
    info["numpy"] = np.__version__
    return info


def run_segmentation_eval(
    cfg: AppConfig,
    frames: int = 60,
    seed: int = 4242,
) -> dict[str, Any]:
    """Evaluate the configured segmenter on fresh, unseen synthetic sweeps."""
    source = make_source(cfg.replace(**{"source.seed": seed, "source.kind": "synthetic"}).source)
    pipe = FoveaPipeline(cfg)
    cm = ConfusionMatrix(cfg.model.num_classes)
    per_band_cm: dict[int, ConfusionMatrix] = {}
    bands = (0.0, 10.0, 20.0, 30.0, 50.0, 100.0)
    map_reports: list[dict[str, Any]] = []
    points = 0
    t0 = time.perf_counter()
    last_labels = np.zeros(cfg.model.num_classes, dtype=np.int64)

    for i in range(frames):
        scan = source.next()
        if scan is None:
            break
        result = pipe.process(scan)
        if result.gt_labels is None:
            continue
        cm.update(result.labels, result.gt_labels)
        points += len(result.labels)
        last_labels += np.bincount(result.labels, minlength=cfg.model.num_classes)[: cfg.model.num_classes]
        r = np.sqrt(result.xyz[:, 0] ** 2 + result.xyz[:, 1] ** 2)  # type: ignore[index]
        for lo, hi in zip(bands, bands[1:], strict=False):
            mask = (r >= lo) & (r < hi)
            if mask.any():
                band_cm = per_band_cm.setdefault(int(lo), ConfusionMatrix(cfg.model.num_classes))
                band_cm.update(result.labels[mask], result.gt_labels[mask])
        if i % 4 == 0:
            world = getattr(source, "world", None)
            if world is not None:
                gt = world.ground_truth()
                map_reports.append(
                    compare_with_ground_truth(
                        result.snapshot, gt["height"], gt["label"], float(gt["cell"]), float(gt["origin"])
                    )
                )
    elapsed = time.perf_counter() - t0
    summary = cm.summary()
    report = {
        "segmenter": cfg.model.arch if cfg.model.checkpoint else "classical",
        "frames": frames,
        "points": points,
        "seconds": round(elapsed, 2),
        "segmentation": {
            "accuracy": summary["accuracy"],
            "miou": summary["miou"],
            "macro_f1": summary["macro_f1"],
            "per_class": summary["classes"],
            "confusion": summary["matrix"],
        },
        "by_distance": [
            {
                "range_m": [lo, lo + 10.0 if lo < 50 else 100.0],
                "accuracy": band_cm.accuracy(),
                "miou": band_cm.miou(),
            }
            for lo, band_cm in sorted(per_band_cm.items())
        ],
        "predicted_distribution": {NAMES[i]: int(v) for i, v in enumerate(last_labels) if v > 0},
        "map_accuracy": _mean_reports(map_reports),
        "latency": pipe.profiler.summary(),
    }
    return report


def _mean_reports(reports: list[dict[str, Any]]) -> dict[str, float]:
    if not reports:
        return {}
    keys = [k for k in reports[0] if isinstance(reports[0][k], (int, float))]
    return {k: float(np.mean([r[k] for r in reports])) for k in keys}


def run_benchmark(cfg: AppConfig, frames: int = 60, out_dir: str | Path = "benchmarks") -> dict[str, Any]:
    """Full latency / memory / accuracy benchmark, written as JSON + Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = make_source(cfg.source)
    pipe = FoveaPipeline(cfg)
    profiler = LatencyProfiler()

    scan_ms: list[float] = []
    pipeline_ms: list[float] = []
    render_ms: list[float] = []
    result = None
    map_reports: list[dict[str, Any]] = []
    world = getattr(source, "world", None)

    from .viz.render import RenderStyle, render_map

    style = RenderStyle(width=cfg.dashboard.width, height=cfg.dashboard.height, extent=60.0)
    for i in range(frames):
        t0 = time.perf_counter()
        sample = source.next()
        if sample is None:
            break
        scan_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        result = pipe.process(sample)
        pipeline_ms.append((time.perf_counter() - t1) * 1000.0)
        if i % 3 == 0:
            t2 = time.perf_counter()
            render_map(result.snapshot, style, tuple(cfg.foveation.radii))
            render_ms.append((time.perf_counter() - t2) * 1000.0)
        if world is not None and i % 5 == 0:
            gt = world.ground_truth()
            map_reports.append(
                compare_with_ground_truth(
                    result.snapshot, gt["height"], gt["label"], float(gt["cell"]), float(gt["origin"])
                )
            )
    if result is None:
        raise RuntimeError("benchmark produced no frames")

    seg_report = run_segmentation_eval(cfg, frames=max(12, frames // 2))
    latency = profiler.summary()
    total = np.asarray(pipeline_ms)
    scan_arr = np.asarray(scan_ms)
    render_arr = np.asarray(render_ms) if render_ms else np.zeros(1)
    stats = result.snapshot.stats
    memory = memory_report(stats, float(total.mean()))
    fov = pipe.map.fov
    cells = int(stats["n_cells"])
    bytes_per_cell = float(stats["memory_bytes"]) / max(cells, 1)

    report: dict[str, Any] = {
        "segmenter": seg_report.get("segmenter", cfg.model.arch),
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "hardware": _hardware(),
        "config": {
            "foveation": cfg.foveation.describe(),
            "max_range_m": fov.max_range,
            "source": dict(getattr(source, "metadata", {})),
            "model": {
                "arch": cfg.model.arch,
                "checkpoint": cfg.model.checkpoint,
                "hidden": cfg.model.hidden,
                "max_points": cfg.model.max_points,
            },
            "frames": frames,
        },
        "latency": {
            "total": {
                "mean_ms": float(total.mean()),
                "p50_ms": float(np.percentile(total, 50)),
                "p95_ms": float(np.percentile(total, 95)),
                "fps_mean": float(1000.0 / max(total.mean(), 1e-9)),
            },
            "segmentation": _stage(pipe.profiler, "segmentation"),
            "mapping": _stage(pipe.profiler, "mapping"),
            "preprocess": _stage(pipe.profiler, "preprocess"),
            "render": {
                "mean_ms": float(render_arr.mean()),
                "p50_ms": float(np.percentile(render_arr, 50)),
                "p95_ms": float(np.percentile(render_arr, 95)),
            },
            "scan_generation": {
                "mean_ms": float(scan_arr.mean()),
                "p50_ms": float(np.percentile(scan_arr, 50)),
                "p95_ms": float(np.percentile(scan_arr, 95)),
            },
            "detail": latency,
        },
        "throughput": {
            "pipeline_fps": float(1000.0 / max(float(total.mean()), 1e-9)),
            "end_to_end_fps": float(
                1000.0 / max(float(total.mean()) + float(scan_arr.mean()) + float(render_arr.mean()), 1e-9)
            ),
        },
        "memory": {
            **memory,
            "bytes_per_cell": bytes_per_cell,
            "cells_per_level": stats.get("cells_per_level", []),
            "dense_foveated_cells": stats.get("dense_foveated_cells", 0),
            "reduction_vs_uniform": memory["compression_vs_uniform"],
            "reduction_vs_voxel3d": memory["compression_vs_voxel3d"],
        },
        "segmentation": seg_report["segmentation"],
        "segmentation_by_distance": seg_report["by_distance"],
        "map_accuracy": _mean_reports(map_reports),
        "foveation_levels": [
            {
                "level": lv.level,
                "cell_size_m": lv.cell_size,
                "inner_radius_m": lv.inner_radius,
                "outer_radius_m": lv.outer_radius,
                "dense_cells": lv.dense_cells,
                "occupied_cells": int(stats.get("cells_per_level", [])[lv.level])
                if lv.level < len(stats.get("cells_per_level", []))
                else 0,
            }
            for lv in fov.levels
        ],
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "RESULTS.md").write_text(render_results_markdown(report), encoding="utf-8")
    return report


def _stage(profiler: LatencyProfiler, name: str) -> dict[str, float]:
    values = profiler.samples.get(name) or [0.0]
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def render_results_markdown(report: dict[str, Any]) -> str:
    lat = report["latency"]
    mem = report["memory"]
    seg = report["segmentation"]
    lines = [
        "# Benchmark results",
        "",
        f"Generated {report['generated_at']} on {report['hardware']['platform']} "
        f"({report['hardware']['cpu_count']} cores, python {report['hardware']['python']}, "
        f"torch {report['hardware']['torch']}).",
        "",
        "## Latency (per frame)",
        "",
        "| stage | mean | p50 | p95 |",
        "| --- | ---: | ---: | ---: |",
        f"| segmentation | {lat['segmentation']['mean_ms']:.2f} ms | {lat['segmentation']['p50_ms']:.2f} ms | {lat['segmentation']['p95_ms']:.2f} ms |",
        f"| foveated map fusion | {lat['mapping']['mean_ms']:.2f} ms | {lat['mapping']['p50_ms']:.2f} ms | {lat['mapping']['p95_ms']:.2f} ms |",
        f"| preprocess | {lat['preprocess']['mean_ms']:.2f} ms | {lat['preprocess']['p50_ms']:.2f} ms | {lat['preprocess']['p95_ms']:.2f} ms |",
        f"| render + PNG | {lat['render']['mean_ms']:.2f} ms | {lat['render']['p50_ms']:.2f} ms | {lat['render']['p95_ms']:.2f} ms |",
        f"| **pipeline total** | **{lat['total']['mean_ms']:.2f} ms** | **{lat['total']['p50_ms']:.2f} ms** | **{lat['total']['p95_ms']:.2f} ms** |",
        f"| sensor simulation | {lat['scan_generation']['mean_ms']:.2f} ms | {lat['scan_generation']['p50_ms']:.2f} ms | {lat['scan_generation']['p95_ms']:.2f} ms |",
        "",
        f"Pipeline throughput **{report['throughput']['pipeline_fps']:.1f} FPS**; "
        f"end-to-end with sensor simulation **{report['throughput']['end_to_end_fps']:.1f} FPS**.",
        "",
        "## Memory",
        "",
        "| representation | size | vs foveated |",
        "| --- | ---: | ---: |",
        f"| foveated 2.5D map ({mem['cells']:,} cells, mean {mem['mean_cell_size_m']:.2f} m) | "
        f"{mem['map_kib']:.0f} KiB | 1.0x |",
        f"| uniform 2.5D, 5 cm, 200 m x 200 m | {mem['uniform_5cm_bytes'] / 2**20:.1f} MiB | "
        f"{mem['compression_vs_uniform']:.1f}x |",
        f"| uniform 3D, 5 cm, 200 m x 200 m x 9 m | {mem['voxel3d_5cm_bytes'] / 2**30:.2f} GiB | "
        f"{mem['compression_vs_voxel3d']:.0f}x |",
        "",
        "## Segmentation",
        "",
        f"Accuracy **{seg['accuracy'] * 100:.1f}%**, mIoU **{seg['miou'] * 100:.1f}%**, macro F1 "
        f"**{seg['macro_f1'] * 100:.1f}%** over {report['segmentation'].get('support', 0) or ''}"
        f"{report.get('config', {}).get('frames', '')} frames.",
        "",
        "| class | IoU | precision | recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in seg["per_class"]:
        if row["iou"] is None:
            continue
        lines.append(
            f"| {row['name']} | {row['iou'] * 100:.1f}% | {row['precision'] * 100:.1f}% | {row['recall'] * 100:.1f}% |"
        )
    lines += ["", "### Accuracy vs distance", "", "| range | accuracy | mIoU |", "| --- | ---: | ---: |"]
    for band in report.get("segmentation_by_distance", []):
        lines.append(
            f"| {band['range_m'][0]:.0f}-{band['range_m'][1]:.0f} m | {band['accuracy'] * 100:.1f}% | "
            f"{band['miou'] * 100:.1f}% |"
        )
    map_acc = report.get("map_accuracy") or {}
    if map_acc:
        lines += [
            "",
            "## Map accuracy vs simulator ground truth",
            "",
            f"- height MAE **{map_acc.get('height_mae', 0):.3f} m**, RMSE **{map_acc.get('height_rmse', 0):.3f} m**",
            f"- height within 0.5 m: **{map_acc.get('height_within_tolerance', 0) * 100:.1f}%**",
            f"- cell label agreement: **{map_acc.get('label_accuracy', 0) * 100:.1f}%**",
            f"- occupied-obstacle IoU: **{map_acc.get('obstacle_iou', 0) * 100:.1f}%**",
        ]
    lines += [
        "",
        "## Foveation schedule",
        "",
        "| level | cell | range | dense cells | occupied cells |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for lv in report["foveation_levels"]:
        lines.append(
            f"| {lv['level']} | {lv['cell_size_m'] * 100:.0f} cm | {lv['inner_radius_m']:.0f}-{lv['outer_radius_m']:.0f} m | "
            f"{lv['dense_cells']:,} | {lv['occupied_cells']:,} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = ["render_results_markdown", "run_benchmark", "run_segmentation_eval"]


def run_realtime_benchmark(
    cfg: AppConfig, frames: int = 60, out_dir: str | Path = "benchmarks"
) -> dict[str, Any]:
    """Measure the live runner: pacing, drops and sweep-to-map latency."""
    from .runtime.realtime import RealtimeRunner

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = RealtimeRunner(cfg, target_hz=cfg.pipeline.target_hz)
    stats = runner.run(max_frames=frames)
    report = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "hardware": _hardware(),
        "config": {
            "source": cfg.source.kind,
            "target_hz": cfg.pipeline.target_hz,
            "budget_ms": cfg.pipeline.max_latency_ms,
            "segmenter": stats.get("segmenter"),
        },
        "frames": frames,
        "stats": stats,
        "passes_budget": bool(stats.get("within_budget", False)),
    }
    (out_dir / "realtime_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Real-time runner benchmark",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| input | {stats.get('input_hz', 0):.1f} Hz |",
        f"| processed | {stats.get('process_hz', 0):.1f} Hz |",
        f"| sweep-to-map p50 | {stats.get('sensor_to_map_ms_p50', 0):.1f} ms |",
        f"| sweep-to-map p95 | {stats.get('sensor_to_map_ms_p95', 0):.1f} ms |",
        f"| budget | {stats.get('latency_budget_ms', 0):.0f} ms |",
        f"| dropped | {stats.get('dropped', 0)} |",
        f"| invalid | {stats.get('invalid', 0)} |",
        f"| within budget | {stats.get('within_budget')} |",
    ]
    (out_dir / "REALTIME.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
