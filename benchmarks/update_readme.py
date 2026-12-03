"""Inject the benchmark tables into README.md between the BENCH markers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "<!-- BENCH:BEGIN -->"
END = "<!-- BENCH:END -->"

# results.json is the default configuration with the trained model; the other
# two files are the same benchmark for the classical segmenter and the fast preset.
RUNS = (
    ("default 5/10/50 cm, 100 m", "results.json"),
    ("default 5/10/50 cm, 100 m", "results_classical.json"),
    ("fast 10/50 cm, 60 m", "results_fast.json"),
)


def _load(name: str) -> dict | None:
    path = ROOT / "benchmarks" / Path(name).name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table(runs: list[tuple[str, dict]]) -> str:
    head = [
        "| configuration | segmenter | cells | sweep→map p50 | sweep→map FPS | accuracy | mIoU |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = []
    for label, rep in runs:
        lat = rep["latency"]["total"]
        seg = rep["segmentation"]
        rows.append(
            f"| {label} | `{rep.get('segmenter', '?')}` | {rep['memory']['cells']:,} "
            f"| {lat['p50_ms']:.1f} ms | {rep['throughput']['pipeline_fps']:.1f} "
            f"| {seg['accuracy'] * 100:.1f}% | {seg['miou']:.3f} |"
        )
    return "\n".join(head + rows)


def main(results: str = "benchmarks/results.json", readme: str = "README.md") -> None:
    primary = _load(results)
    if primary is None:
        raise SystemExit(f"missing {results}")
    runs = [(label, rep) for (label, name) in RUNS if (rep := _load(name)) is not None]
    hw = primary["hardware"]
    mem = primary["memory"]
    acc = primary["map_accuracy"]
    seg = primary["segmentation"]
    lat = primary["latency"]

    lines = [
        f"Measured on {hw['platform']}, {hw['cpu_count']} cores, python {hw['python']}, "
        f"torch {hw['torch']} — single process, CPU only, no GPU, synthetic 32-beam sensor "
        f"({primary['config']['frames']} frames, sensor simulation excluded from the pipeline figure).",
        "",
        table(runs),
        "",
        f"Sweep-to-map is `preprocess + segmentation + fusion` only. The default configuration with the "
        f"trained PointNet spends {lat['segmentation']['p50_ms']:.0f} ms in segmentation and "
        f"{lat['mapping']['p50_ms']:.0f} ms fusing {mem['cells']:,} cells; the same map with the "
        f"geometric baseline costs a few milliseconds per sweep. On a GPU the network is not the "
        f"bottleneck any more — the map engine is, which is why it is the part optimised here.",
        "",
        f"**Memory.** {mem['map_kib'] / 1024:.1f} MiB for {mem['cells']:,} cells — "
        f"{mem['compression_vs_uniform']:.1f}x smaller than a uniform 5 cm 2.5D grid "
        f"({mem['uniform_5cm_bytes'] / 2**20:.0f} MiB) and "
        f"{mem['compression_vs_voxel3d']:,.0f}x smaller than uniform 5 cm voxels over the same "
        f"volume ({mem['voxel3d_5cm_bytes'] / 2**30:.1f} GiB).",
        "",
        f"**Map accuracy** against the simulator's own height field: elevation MAE "
        f"{acc['height_mae'] * 100:.1f} cm, {acc['height_within_tolerance'] * 100:.1f}% of ground cells "
        f"within 0.5 m, label agreement {acc['label_accuracy'] * 100:.1f}%, obstacle IoU "
        f"{acc['obstacle_iou']:.2f}.",
        "",
        "**Segmentation per distance band** (PointNet run): "
        + ", ".join(
            f"{int(b['range_m'][0])}–{int(b['range_m'][1])} m {b['accuracy'] * 100:.1f}%"
            for b in primary["segmentation_by_distance"]
        )
        + ".",
        "",
        "Full report: [benchmarks/RESULTS.md](benchmarks/RESULTS.md) · raw numbers: "
        "[benchmarks/results.json](benchmarks/results.json) · methodology: "
        "[docs/BENCHMARKS.md](docs/BENCHMARKS.md).",
    ]
    del seg
    path = ROOT / readme
    text = path.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        raise SystemExit("markers not found in README")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{BEGIN}\n" + "\n".join(lines) + f"\n{END}{tail}", encoding="utf-8")
    print(f"README results section updated from {results}")


if __name__ == "__main__":
    main()
