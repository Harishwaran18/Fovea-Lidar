# CARLA integration

Fovea-Lidar talks to CARLA through its Python client. Nothing is imported at
module load time, so the package works without CARLA installed; the bridge
raises a helpful error only when you ask for it.

## Requirements

* A running CARLA server (0.9.15+ tested against the API layout below).
* The matching Python client:

```bash
pip install carla==0.9.15        # use the wheel that matches your server
export CARLA_ROOT=/path/to/CARLA_0.9.15
```

## Run

```bash
# terminal 1
./CarlaUE4.sh -quality-level=Low -windowed -ResX=1280 -ResY=720

# terminal 2
fovea-lidar carla --host 127.0.0.1 --port 2000 --dashboard-port 8000
# or, equivalently:
fovea-lidar serve --source carla
```

The dashboard then shows the live CARLA LiDAR instead of the synthetic city;
everything else (foveation, memory accounting, layers, controls) is identical.

## What the bridge does

* Spawns one `sensor.lidar.ray_cast` on the ego vehicle
  (`range=100`, `channels=32`, `points_per_second=560000`, `rotation_frequency=10`).
* Converts CARLA's left-handed frame to the right-handed frame used here:
  `(x, y, z)_carla → (x, -y, z)` and negates the yaw.
* Publishes a `Scan` per sweep with the sensor pose in world coordinates, so
  the map can re-centre correctly (`Scan.pose`).
* Optionally consumes the semantic LiDAR tagger (`sensor.lidar.ray_cast_semantic`)
  to provide ground-truth labels for accuracy reporting; without it the map is
  built from predicted labels only and no accuracy is reported.

## Configuration

| key | default | meaning |
| --- | --- | --- |
| `source.kind` | `synthetic` | set to `carla` |
| `source.carla_host` | `127.0.0.1` | server host |
| `source.carla_port` | `2000` | server port |
| `source.carla_role` | `hero` | role name of the ego vehicle |
| `source.carla_semantic` | `true` | use the semantic LiDAR tagger |
| `source.carla_timeout` | `5.0` | seconds to wait for a sweep |

```yaml
source:
  kind: carla
  carla_host: 127.0.0.1
  carla_port: 2000
  carla_semantic: true
```

## Offline reproduction

Record a session with `Scan`s and replay it deterministically:

```python
from fovea_lidar.io import ReplayWriter, ReplayReader
from fovea_lidar.sim.sources import make_source
from fovea_lidar.config import AppConfig

cfg = AppConfig.from_dict({"source": {"kind": "carla"}})
src = make_source(cfg.source)
writer = ReplayWriter()
for _ in range(200):
    writer.append(src.next())
writer.save("artifacts/carla_drive.npz")
```

```bash
fovea-lidar serve --source replay --path artifacts/carla_drive.npz
fovea-lidar benchmark --config configs/default.yaml   # same numbers, no server
```

## Latency budget on a real vehicle

Only the sweep→map path matters on the vehicle; the dashboard is a ground
station. In this repository that path is `preprocess + segmentation + fusion`,
reported separately from the renderer and the sensor simulation, see
[BENCHMARKS.md](BENCHMARKS.md). Swapping the classical segmenter for a trained
PointNet changes only that stage.
