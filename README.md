<h1 align="center">Fovea-Lidar</h1>

<p align="center">
  <b>Foveated 2.5D semantic mapping for LiDAR point clouds.</b><br/>
  Variable-resolution elevation grids · deep semantic segmentation · real-time dashboard · synthetic city · CARLA bridge
</p>

<p align="center">
  <img alt="ci" src="https://github.com/Harishwaran18/Fovea-Lidar/actions/workflows/ci.yml/badge.svg" />
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-3572A5" />
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-blue" />
  <img alt="tests" src="https://img.shields.io/badge/tests-101%20passing-brightgreen" />
</p>

---

Autonomous driving needs a map that is **precise where it matters** and **cheap
everywhere else**. A 3D voxel grid at 5 cm keeps every detail and needs
**42.9 GiB** for a 200 m × 200 m × 9 m volume. A flat occupancy grid is cheap but
throws away the height of curbs, potholes and overhangs.

Fovea-Lidar does what the human eye does: it renders the immediate surroundings
in high detail and simplifies the periphery. The result is a **2.5D semantic
elevation map** — an elevation surface plus terrain/obstacle/dynamic layers —
whose cell size grows with distance:

| ring | cell size | coverage |
| --- | ---: | --- |
| fovea | **5 cm** | 0 – 10 m |
| mid | **10 cm** | 10 – 50 m |
| periphery | **50 cm** | 50 – 100 m |

The projection from 3D to 2.5D is **exact**: the rings form a nested, gap-free,
overlap-free tiling, so no point is dropped, duplicated or shifted at a ring
boundary. That property is proven by construction and enforced by the test
suite.

**Headline results** (single 4-core CPU, no GPU, 60-frame benchmark):

* **99.1 %** point-wise accuracy / **0.795 mIoU** with the trained PointNet,
  **84.8 %** with the geometric baseline that needs no training.
* Elevation error on drivable cells: **14.5 cm MAE**, 94 % of cells within 0.5 m.
* **9x** less memory than a uniform 5 cm 2.5D grid, **1 650x** less than 5 cm
  voxels, with 5 cm detail inside 10 m.
* **48 FPS** sweep-to-map with the 60 m preset, **11 FPS** with the 100 m
  preset and the classical segmenter.

<p align="center">
  <img src="docs/assets/dashboard.png" width="960" alt="live dashboard with the trained segmenter" />
  <br />
  <em>Live dashboard, trained PointNet, 100 m range: 5 cm cells in the centre ring,
  10 cm in the middle ring, 50 cm in the periphery. 214 k cells in 25 MiB.</em>
</p>

## Why it is fast

The map is sparse (only occupied cells exist) *and* foveated (peripheral cells
are coarse). Both effects compound:

| representation | cells | memory |
| --- | ---: | ---: |
| uniform 3D voxels @ 5 cm | 2.88 G | 42.9 GiB |
| uniform 2.5D grid @ 5 cm | 16.0 M | 244 MiB |
| **foveated 2.5D (this repo)** | 1.24 M dense / 26 k–234 k occupied | **3–27 MiB** |

A live scene keeps 26 000 (60 m preset) to 234 000 (100 m preset) cells in
memory — **9x** less than the uniform 2.5D grid and **1 650x** less than the 3D
voxel grid — while keeping 5 cm detail exactly where the vehicle drives.

## Demo

<p align="center">
  <img src="docs/assets/modes.png" width="900" alt="render modes" />
</p>

Seven layers are rendered from the same snapshot: semantic classes, **cell size
(foveation)**, elevation, drivability, point density, confidence and dynamic
evidence.

## Quick start

```bash
git clone https://github.com/Harishwaran18/Fovea-Lidar.git
cd Fovea-Lidar
python -m pip install -e ".[dev]"     # add ".[torch]" for the neural models

fovea-lidar info                       # foveation schedule + full config
fovea-lidar demo --frames 40           # headless run -> artifacts/demo/
fovea-lidar serve                      # dashboard on http://localhost:8000
```

A trained PointNet is committed at
`artifacts/checkpoints/best_pointnet.pt` (117 k parameters, 14 epochs on 480
synthetic sweeps, val mIoU **0.82**), so the accurate path works out of the box:

```bash
fovea-lidar serve --checkpoint artifacts/checkpoints/best_pointnet.pt
```

Open <http://localhost:8000>, press `space` to pause, `1`–`7` to switch layers.
The dashboard streams PNG frames plus JSON stats over a WebSocket; no polling,
no client-side rendering.

### Train a model (CPU friendly)

```bash
fovea-lidar train --train-config configs/train_synthetic.yaml --arch pointnet
fovea-lidar serve --checkpoint artifacts/checkpoints/best_pointnet.pt
```

### Benchmark

```bash
fovea-lidar benchmark --frames 80 --out benchmarks
cat benchmarks/RESULTS.md
```

### CARLA

```bash
pip install carla==0.9.15
fovea-lidar carla --host 127.0.0.1 --port 2000
```

See [docs/CARLA.md](docs/CARLA.md) for the sensor setup, frame conventions and
how to record/replay a drive.

## Command line

| command | what it does |
| --- | --- |
| `fovea-lidar info` | print the foveation schedule and the effective configuration |
| `fovea-lidar demo` | headless run, writes map/report PNGs, `summary.json` and optionally a replay |
| `fovea-lidar serve` | real-time dashboard (FastAPI + WebSocket) |
| `fovea-lidar map -i cloud.npz` | map a single point-cloud file and save a render |
| `fovea-lidar train` | train PointNet / PointNet++ / sparse-conv on the synthetic city |
| `fovea-lidar evaluate` | accuracy, mIoU, per-class and per-distance evaluation |
| `fovea-lidar benchmark` | latency, throughput, memory and accuracy report (JSON + Markdown) |
| `fovea-lidar carla` | stream a live CARLA LiDAR into the dashboard |
| `fovea-lidar run` | headless live loop with bounded queues, replay recording and map publishing |
| `fovea-lidar export` | export a checkpoint to ONNX for ONNX Runtime / TensorRT |
| `fovea-lidar ros2` | subscribe to ROS 2 `PointCloud2` + odometry and publish the map |

`--checkpoint` picks the architecture from the file itself, so
`fovea-lidar serve --checkpoint model.pt` never silently falls back to the
baseline. Pass `--arch` only to override it.

Live LiDAR over UDP, ROS 2 input, map publication, device profiles and the
latency budget are covered in [docs/REALTIME.md](docs/REALTIME.md). Ready-made
profiles live in `configs/realtime_laptop.yaml`, `configs/realtime_jetson.yaml`
and `configs/realtime_ros2.yaml`; `Dockerfile.realtime`,
`docker-compose.realtime.yml` and `systemd/fovea-lidar.service` cover deployment.

## Python API

```python
from fovea_lidar import AppConfig, FoveaPipeline, make_source

cfg = AppConfig.load("configs/default.yaml")
pipe, source = FoveaPipeline(cfg), make_source(cfg.source)

for _ in range(10):
    result = pipe.process(source.next())

snap = result.snapshot          # MapSnapshot: arrays + per-frame stats
print(result.stats["frame_ms"], result.stats["memory"]["compression_vs_uniform"])
print(result.evaluate())        # accuracy / mIoU / per-distance bands (synthetic ground truth)
```

`MapSnapshot` exposes `height`, `ground_z`, `dominant`, `class_score`,
`confidence`, `dynamic`, `traversable`, `slope`, `size`, `n_points`, … as plain
numpy arrays, and `save()/load()` for `.npz` persistence.

## How it works

1. **Foveated tiling.** The ±100 m ROI is split into nested rings. A point takes
   the finest cell whose footprint is entirely outside the previous ring, so
   leaves tile the plane exactly (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).
2. **Semantic segmentation.** A classical geometric baseline or a neural model
   (PointNet, PointNet++, submanifold sparse conv) labels every point.
3. **Temporal 2.5D fusion.** Per-cell height statistics, class evidence and
   dynamic evidence are fused with EMAs; a 1 m ground grid (percentile seeds +
   pyramid hole filling + bilinear sampling) gives a smooth drivable surface,
   and cells unobserved for N frames are pruned.
4. **Re-centring.** When the vehicle moves 2.5 m the map re-buckets cells into
   the new ring schedule, so the 5 cm fovea always travels with the car and
   memory stays bounded.
5. **Render & stream.** A numpy rasteriser splats cells into a shaded image;
   the dashboard pushes it with live statistics.

## Repository layout

```
src/fovea_lidar/
  grid/        foveation.py (ring schedule, exact projection) · elevation.py (fusion, ground, pruning)
  model/       classical · pointnet · pointnet2 · sparseconv · dataset · engine · losses · segmenter · export
  sim/         synthetic.py (city ray-caster) · sources.py (synthetic/replay/file/CARLA) · carla.py
  viz/         render.py (raster + 7 modes) · report.py · dashboard.py · static/index.html
  io/          cloud.py (npz/npy/bin/ply) · replay.py · live.py (Velodyne/Ouster UDP)
  runtime/     realtime.py (queues/backpressure) · publishers.py · pose.py · validation.py · ros2_node.py
  pipeline.py  config.py  geometry.py  metrics.py  benchmarks.py  labels.py  types.py  cli.py
configs/       default · fast · train_synthetic · train_sparseconv
tests/         unit + integration tests: projection, fusion, live packets, runtime, models, dashboard, CLI
benchmarks/    runner + figure generator + generated results
docs/          architecture · CARLA · real-time · benchmarks · assets
```

## Results

<!-- BENCH:BEGIN -->
Measured on Linux-6.8.0-1055-gke-x86_64-with-glibc2.41, 4 cores, python 3.13.15, torch 2.15.0+cpu — single process, CPU only, no GPU, synthetic 32-beam sensor (60 frames, sensor simulation excluded from the pipeline figure).

| configuration | segmenter | cells | sweep→map p50 | sweep→map FPS | accuracy | mIoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| default 5/10/50 cm, 100 m | `pointnet` | 233,963 | 202.0 ms | 4.8 | 99.1% | 0.795 |
| default 5/10/50 cm, 100 m | `classical` | 233,963 | 87.7 ms | 10.9 | 84.8% | 0.470 |
| fast 10/50 cm, 60 m | `classical` | 26,342 | 19.6 ms | 48.3 | 77.0% | 0.419 |

Sweep-to-map is `preprocess + segmentation + fusion` only. The default configuration with the trained PointNet spends 123 ms in segmentation and 73 ms fusing 233,963 cells; the same map with the geometric baseline costs a few milliseconds per sweep. On a GPU the network is not the bottleneck any more — the map engine is, which is why it is the part optimised here.

**Memory.** 26.7 MiB for 233,963 cells — 9.1x smaller than a uniform 5 cm 2.5D grid (244 MiB) and 1,646x smaller than uniform 5 cm voxels over the same volume (42.9 GiB).

**Map accuracy** against the simulator's own height field: elevation MAE 14.5 cm, 93.9% of ground cells within 0.5 m, label agreement 93.8%, obstacle IoU 0.43.

**Segmentation per distance band** (PointNet run): 0–10 m 97.6%, 10–20 m 96.7%, 20–30 m 98.7%, 30–40 m 99.8%, 50–100 m 98.9%.

Full report: [benchmarks/RESULTS.md](benchmarks/RESULTS.md) · raw numbers: [benchmarks/results.json](benchmarks/results.json) · methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
<!-- BENCH:END -->

## Testing

```bash
make test        # pytest
make cov         # coverage report
make lint        # ruff
make type        # mypy
```

The suite covers the projection invariants (containment, exact tiling, key
packing), temporal fusion and pruning, re-centring consistency, all three neural
backends (forward, backward, checkpoint round-trip), the dashboard (REST +
WebSocket), cloud/replay I/O, the CLI and the CARLA pose conversion.

## Limitations and roadmap

* The synthetic world is a 2.5D height field: no overhangs, no multi-storey
  geometry. The map itself is 2.5D by design; multi-layer cells are the natural
  next step (see roadmap).
* Ground truth comes from the simulator or from a semantic LiDAR tagger in
  CARLA; on a real vehicle you would label a calibration set instead.
* Neural training is CPU-scale here (117 k parameters, 14 epochs, 480 sweeps →
  val mIoU 0.82). The architecture scales, the hardware does not.

Roadmap: multi-surface cells (bridges, tunnels), learned per-cell uncertainty,
motion-compensated dynamic layers, ROS 2 node, TensorRT export.

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Citation

```bibtex
@software{fovea_lidar_2025,
  title  = {Fovea-Lidar: foveated 2.5D semantic mapping for LiDAR point clouds},
  author = {Harishwaran R},
  year   = {2025},
  url    = {https://github.com/Harishwaran18/Fovea-Lidar}
}
```
