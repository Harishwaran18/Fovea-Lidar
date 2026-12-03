# Real-time deployment

This page describes how to run Fovea-Lidar against a live LiDAR and how another
process consumes the map. The same code path is used for a vehicle, a robot or
an embedded CPU: decode packets, fuse the newest sweep, publish a bounded map.

## Data path

```
UDP / ROS 2 / replay
        │
        ▼
  scan validation  ──reject──►  counter (never blocks the loop)
        │
        ▼
  bounded queue (latest wins)
        │
        ▼
  FoveaPipeline: preprocess → segmentation → foveated map
        │
        ├──► map snapshot → UDP / ZeroMQ / ROS 2 at output.rate_hz
        └──► dashboard / replay writer at its own rate
```

Ingest, mapping and publishing run in separate threads. A slow consumer cannot
grow end-to-end latency: when the queue is full the oldest sweep is dropped and
`stats["dropped"]` increases.

## Live UDP LiDAR

```yaml
source:
  kind: udp
  udp_host: 0.0.0.0
  udp_port: 7502
  udp_decoder: velodyne   # velodyne | ouster | frame
  sensor_model: vlp-16    # selects channel count where it matters
  udp_timeout_s: 1.0
  sensor_timeout_s: 2.0
  max_scan_age_s: 0.5

pipeline:
  target_hz: 10.0
  queue_size: 4
  max_latency_ms: 100.0
  validate_scans: true
  min_points: 64
  time_based_decay: true
  fallback_to_classical: true
  probe_segmenter: true   # measure one forward pass at startup
```

Run it:

```bash
fovea-lidar run --config configs/default.yaml --source udp --duration 60 --record artifacts/live.npz
```

`fovea-lidar run` prints a JSON telemetry snapshot on exit. `--log-every 1`
adds one JSON line per second for a service manager. `--publish` enables the map
publisher, and `--host` / `--port` override `output.host` / `output.port`.

When `pipeline.probe_segmenter` is on, startup runs one forward pass on 4096
points. A model that cannot finish inside `pipeline.max_latency_ms` is replaced
by the classical segmenter and the reason is reported in `segmenter_error`.

### Supported wire formats

* `velodyne` — VLP-16/32 packets: 12 blocks of 100 bytes, 2-byte flag, 2-byte
  azimuth in 0.01°, then 16 or 32 channels of `distance` (2 mm units) and
  intensity. A sweep ends when azimuth wraps by more than 5°.
* `ouster` — OS-0/1/2 packets: 32-byte header, 16 blocks of 16 channels,
  `range` in millimetres, reflectivity and azimuth in 0.01°. The header
  timestamp (nanoseconds) is used as the scan time when present.
* `frame` — one whole frame per datagram, useful for a custom driver or a
  recorded stream. Format: `b"FVL1"`, `float64` timestamp, `uint32` point count,
  `float32` xyz, `float32` intensity.

`fovea_lidar.io.live` also exposes `encode_*` helpers so a driver or a test can
produce valid packets without vendor hardware.

## Publishing the map

```yaml
output:
  publish: true
  transport: udp      # udp | zmq | ros2
  format: npz         # npz | msgpack
  rate_hz: 5.0
  host: 127.0.0.1
  port: 7600
  topic: /fovea/map   # ROS 2 only
```

UDP datagrams are chunked. Each datagram starts with a 12-byte header:

| field | type | meaning |
| --- | --- | --- |
| magic | 4 bytes | `FVM1` |
| message id | `uint32` | increments once per snapshot |
| chunk index | `uint16` | 0-based |
| chunk count | `uint16` | number of chunks in the message |

Reassemble chunks by `message id`, concatenate in `chunk index` order, then call
`MapSnapshot.from_payload(payload, format)`. The payload contains cell centres,
size, ground height, height, dominant class, class scores, confidence, dynamic
probability and traversability, plus the map origin and timestamp.

```python
import socket
import struct
from fovea_lidar.grid.elevation import MapSnapshot

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 7600))
chunks, count = {}, None
while count is None or len(chunks) < count:
    packet, _ = sock.recvfrom(2048)
    magic, msg_id, index, count = struct.unpack("<4sIHH", packet[:12])
    chunks[index] = packet[12:]
snapshot = MapSnapshot.from_payload(b"".join(chunks[i] for i in range(count)), "npz")
print(snapshot.n_cells, snapshot.origin, snapshot["dominant"].shape)
```

ZeroMQ uses a `PUB` socket bound to `tcp://host:port` and sends the payload
without chunking. Install with `pip install -e '.[zmq]'`.

ROS 2 publishes `sensor_msgs/PointCloud2` and `nav_msgs/OccupancyGrid` on
`output.topic`. It needs a sourced ROS 2 environment; the core package does not
import ROS.

## ROS 2 input

The node subscribes to a `sensor_msgs/PointCloud2` and a
`nav_msgs/Odometry`, runs the mapping pipeline, and publishes the map plus a
JSON stats topic:

```bash
fovea-lidar ros2 --config configs/realtime_ros2.yaml
```

The helper conversions in `fovea_lidar.runtime.ros2_node` are pure numpy and can
be tested without a ROS installation.

## Latency and health

`RealtimeRunner.stats()` reports:

* `sensor_to_map_ms_p50` / `_p95` — arrival-to-published latency,
* `scan_age_p95_ms` — how long a sweep waited in the queue,
* `latency_budget_ms` and `within_budget`,
* `dropped`, `invalid`, `queue_depth`, `input_hz`, `process_hz`,
* `sensor.stale` — the watchdog tripped because no valid sweep arrived,
* `map.cells` and `map.memory_bytes`.

The dashboard exposes the same data at `GET /api/realtime`; `GET /healthz`
returns HTTP 503 when the sensor is stale or the map has no cells.

### Reference measurement

`fovea-lidar benchmark --config configs/fast.yaml --frames 40 --realtime` on a
4-core x86 container, classical segmenter, 60 m preset:

| metric | value |
| --- | --- |
| input | 10.0 Hz |
| processed | 10.0 Hz |
| sweep-to-map p50 | 24.2 ms |
| sweep-to-map p95 | 33.7 ms |
| dropped | 0 |
| invalid | 0 |
| within budget (100 ms) | yes |

The 100 m default preset is best-effort: on the same 4-core container it
reaches roughly 140 ms p50 / 260 ms p95 after the map grows past ~150k cells.
Use the fast preset when the budget is hard.

## Device profiles

* `configs/realtime_laptop.yaml` — 100 m, ONNX, 10 Hz, UDP input.
* `configs/realtime_jetson.yaml` — 60 m fast preset, classical, msgpack, low
  render rate.
* `configs/realtime_ros2.yaml` — ROS 2 input and map topics.

## Faster inference

Export a trained checkpoint to ONNX and use it directly:

```bash
fovea-lidar export --checkpoint artifacts/checkpoints/best_pointnet.pt --out artifacts/checkpoints/model.onnx
fovea-lidar run --source udp --checkpoint artifacts/checkpoints/model.onnx
```

The exporter keeps the point axis dynamic, so one file serves any sweep size.
`OnnxSegmenter` subsamples to `model.max_points` and propagates labels back to
the full sweep. Install `pip install -e '.[onnx]'` for `onnx` + `onnxruntime`.

## Deployment

The real-time image builds for x86 and, with an L4T base image, for Jetson:

```bash
docker build -f Dockerfile.realtime -t fovea-lidar:realtime .
docker compose -f docker-compose.realtime.yml up -d
```

`network_mode: host` is required for sensor UDP. The compose file mounts
`configs/` read-only and records to `artifacts/live.npz`.

For a native install, copy `systemd/fovea-lidar.service`, adjust the working
directory and user, then `systemctl enable --now fovea-lidar`.

## Regression replay

`tests/data/drive_clip.npz` is a five-sweep clip; `tests/test_replay_regression.py`
replays it and compares cell counts and confidence against
`tests/data/drive_clip.json`. CI also runs
`fovea-lidar benchmark --realtime` as a smoke test.

## Embedded checklist

* Set `pipeline.max_points` and `model.max_points` to the largest sweep the CPU
  can segment inside the budget; voxel subsampling keeps the rest of the map.
* Keep `pipeline.queue_size` small (2–4). A deep queue hides a slow stage but
  adds latency.
* Use `model.arch: classical` as a fallback; `pipeline.fallback_to_classical`
  keeps the map alive if a model fails to load.
* Prefer `output.format: npz` for Python consumers and `msgpack` for a
  non-Python ECU.
* Monitor `sensor_to_map_ms_p95` and `sensor.stale`; both are exported as JSON.
