# Architecture

Fovea-Lidar is a streaming pipeline: every LiDAR sweep goes through
**preprocess → semantic segmentation → foveated fusion → render**.

```
                     ┌──────────────────────────────────────────────────────────────┐
 raw sweep           │                        FoveaPipeline                         │
 (N x 3 points)      │                                                              │
   │                 │  ┌────────────┐   ┌──────────────────┐   ┌────────────────┐  │
   ├── intensity ───▶│  │ preprocess │──▶│   segmenter      │──▶│  ElevationMap  │  │
   │   labels?       │  │  (filter,  │   │ classical /      │   │  (variable     │  │
   │                 │  │  voxel     │   │ PointNet /       │   │   resolution   │  │
   │                 │  │  subsample)│   │ PointNet++ /     │   │   2.5D fusion) │  │
   │                 │  └────────────┘   │ sparse conv)     │   └───────┬────────┘  │
   │                 │                   └──────────────────┘           │           │
   └─────────────────┴──────────────────────────────────────────────────┼───────────┘
                                                                        ▼
                                                        MapSnapshot (arrays + stats)
                                                                        │
                                          ┌─────────────────────────────┼──────────────────────┐
                                          ▼                             ▼                      ▼
                                   render_map()                  MemoryReport          metrics / JSON
                                  (numpy raster)              (vs uniform 2.5D/3D)     (accuracy, IoU)
                                          │
                              ┌───────────┴────────────┐
                              ▼                        ▼
                        PNG / report image     FastAPI dashboard (WebSocket)
```

## 1. The foveated grid (`grid/foveation.py`)

The ROI is a square of **±100 m** around the map centre. It is decomposed into
**nested rings**. Every ring `i` has a cell size `s_i` and an outer radius `r_i`
(default: `0.05 m` up to `10 m`, `0.10 m` up to `50 m`, `0.50 m` up to `100 m`).
Sizes must be nested (`s_{i+1} = k·s_i`, `k ∈ ℕ`), which is validated at
construction time.

A point is assigned to the **finest admissible level**:

```
level(p) = max { i : d_min(cell_i(p)) >= r_{i-1} }      (r_{-1} = 0)
```

where `d_min(cell)` is the Chebyshev distance from the origin to the closest
point of the cell and `cell_i(p)` is the cell of size `s_i` that contains `p`.

Two properties follow directly, and both are enforced by tests
(`tests/test_foveation.py`):

1. **Exact tiling, no overlap.** A leaf is only used when the coarser cell is
   *not* admissible, so two leaves can never share area — they would have to
   share an ancestor that is admissible for both.
2. **No data loss.** Every point is inside its assigned cell by construction
   (the cell is chosen from the point's own index), so the 3D → 2.5D projection
   cannot drop or shift a point.

Cell identity is a single `int64` key `(level, ix, iy)` packed as
`level << 58 | (ix + 2^28) << 29 | (iy + 2^28)`, which makes set operations
(merge, search, parent lookup) plain integer comparisons.

Because the rings are **nested**, moving the map centre by one ring width only
merges or splits cells along ring boundaries. This is what makes the
re-centring cheap enough to run online (`recenter_distance = 2.5 m`).

Dense cell count for the default schedule: **1,242,000** cells versus
**16,000,000** for a uniform 5 cm grid over the same ROI (12.9x fewer cells
before any occupancy filtering).

## 2. Elevation map (`grid/elevation.py`)

`ElevationMap` keeps one struct-of-arrays record per occupied cell:

| field | meaning |
| --- | --- |
| `z_min`, `z_max`, `z_mean` | EMA-filtered height statistics |
| `n_points`, `n_obs` | points in the current sweep / sweeps seen |
| `ground_z`, `height` | estimated ground and height above it |
| `class_score[10]` | EMA of per-class evidence |
| `dynamic` | EMA of dynamic evidence, decayed each frame |
| `traversable`, `confidence`, `dominant` | derived layers |

Per frame:

1. **Aggregate** points into cells (`np.unique` + `np.add.at`-style reductions).
2. **Fuse** into the persistent state with exponential moving averages; new
   cells are inserted into the sorted key array with `np.insert` (no full sort),
   existing cells are updated in place.
3. **Ground estimation**: a 1 m grid of block-wise ground seeds (percentile of
   `z_min`) is smoothed, hole-filled with a pyramid filter and bilinearly
   sampled per cell. This handles curbs, ramps and slopes without a plane fit.
4. **Derived layers**: `height = z_max - ground_z`, `slope` from the ground
   gradient, `traversable = height < 0.2 m ∧ slope < 20° ∧ ¬dynamic`.
5. **Prune** cells older than `max_cell_age` frames.

Costs are `O(n_cells)` per frame, and memory is bounded by the ROI because
cells outside it are dropped when the map re-centres.

## 3. Segmentation (`model/`)

| backend | file | notes |
| --- | --- | --- |
| `classical` | `model/classical.py` | geometric baseline: local ground plane, height/normal/range features, rule-based classes. ~1 ms, no training. |
| `pointnet` | `model/pointnet.py` | per-point MLP + max-pooled global context. ~117 k params at `hidden=32`. |
| `pointnet2` | `model/pointnet.py` | Set Abstraction / Feature Propagation with ball queries, pure PyTorch. |
| `sparseconv` | `model/sparseconv.py` | submanifold sparse convolution on a hashed voxel grid (3x3x3 kernel) + sparse U-Net. Dependency free. |

All backends expose `predict(cloud) -> uint8[N]` and
`predict_proba(cloud) -> float32[N, 10]` (`model/segmenter.py`). The neural
wrappers subsample to `max_points`, run inference in `eval()` mode and
propagate logits back to the full cloud with nearest-voxel lookup.

Training (`model/engine.py`) streams labelled sweeps from the synthetic city,
applies rotation/scale jitter, class-balanced cross-entropy + Lovász-Softmax,
cosine LR, gradient clipping, validation mIoU with best-checkpoint tracking.

## 4. Rendering (`viz/`)

`viz/render.py` is a dependency-free top-down rasteriser: cells are splatted
into a `float32` image with a painter's algorithm (distance-ordered), shaded by
a height hillshade computed from a pyramid-filled depth buffer, then encoded to
PNG with Pillow. Seven render modes: `semantic`, `resolution`, `elevation`,
`traversability`, `density`, `confidence`, `dynamic`.

`viz/report.py` composes multi-panel report images; `viz/dashboard.py` is the
real-time server.

## 5. Dashboard

```
browser ──ws──▶ FastAPI ──run_in_executor──▶ DashboardState.step()
             │                                   │
             │◀── JSON stats + PNG frame ────────┘
```

The frame loop runs at `dashboard.fps` in a worker thread; each frame emits a
JSON stats document and a PNG over the same socket (text frame then binary
frame), so the UI never polls the map. Control messages (`mode`, `extent`,
`rings`, `foveation`, `segmenter`, `pause`, `reset`) go the other way and are
applied in the same thread that renders, which keeps the state consistent.

## 6. Data flow for other sensors

`sim/sources.py` defines the `ScanSource` protocol (`next()`, `reset()`,
`metadata`). Four implementations ship: `synthetic`, `replay`, `file`, `carla`.
Adding a sensor means implementing one method — the rest of the pipeline is
unchanged.

See [CARLA.md](CARLA.md) for the simulator bridge.
