# Benchmark methodology

Every number quoted in the README is produced by `fovea-lidar benchmark`, which
writes `benchmarks/results.json` and `benchmarks/RESULTS.md`. Nothing is
hard-coded; re-run it on your hardware to reproduce or contradict the tables.

```bash
fovea-lidar benchmark --frames 80 --out benchmarks
python benchmarks/update_readme.py        # refresh the README results section
python benchmarks/make_figures.py         # refresh docs/assets/*
```

## Scenarios

| what | how |
| --- | --- |
| sensor | synthetic 32-beam, 1024 azimuth bins, 100 m range, 10 Hz, 2 cm noise, 2 % dropout |
| world | 400 m × 400 m procedural city (`CityConfig(seed=7)`), sinusoid ego path at 7 m/s |
| warm-up | the first frames are discarded by the profiler (queue settling) |
| segmentation | classical geometric baseline unless a checkpoint is given |
| accuracy | 30 fresh sweeps from an unseen seed (4242), never used for training |

## What is measured

* **Latency** per stage (`preprocess`, `segmentation`, `mapping`), pipeline total
  and the sensor simulation, reported as mean / p50 / p95.
* **Throughput** sweep-to-map (pipeline only) and end-to-end (simulator + pipeline + render).
* **Memory** of the live map (sum of the struct-of-arrays state) against two
  baselines covering the same volume:
  * uniform 2.5D at 5 cm (16 bytes/cell),
  * uniform 3D at 5 cm (the same record over `200 m × 200 m × 9 m`).

  The baselines use a *minimal* 16 B record while the foveated map keeps ~9 float
  layers, so the reported compression is conservative.
* **Segmentation** accuracy, mIoU, macro F1, per-class precision/recall and
  accuracy per range band (0–10, 10–20, 20–30, 30–50, 50–100 m).
* **Map accuracy** against the simulator's ground-truth height field: height
  MAE/RMSE, fraction of cells within 0.5 m, label agreement, obstacle IoU.

## Reproducibility notes

* Timings are single-process CPU (no GPU) and depend strongly on the machine;
  the JSON records the CPU count, Python and torch versions.
* The simulator is a numpy ray caster and is *not* part of the on-vehicle
  budget — it stands in for the LiDAR driver. Both numbers are reported so the
  split is explicit.
* `benchmarks/results.json` is checked in so the README table is traceable to a
  specific run.
