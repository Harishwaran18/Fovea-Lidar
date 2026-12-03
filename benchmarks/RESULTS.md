# Benchmark results

Generated 2026-12-03T14:14:46+00:00 on Linux-6.8.0-1055-gke-x86_64-with-glibc2.41 (4 cores, python 3.13.15, torch 2.15.0+cpu).

## Latency (per frame)

| stage | mean | p50 | p95 |
| --- | ---: | ---: | ---: |
| segmentation | 124.33 ms | 123.25 ms | 140.15 ms |
| foveated map fusion | 67.53 ms | 72.76 ms | 92.35 ms |
| preprocess | 15.17 ms | 0.15 ms | 84.79 ms |
| render + PNG | 112.04 ms | 101.26 ms | 156.35 ms |
| **pipeline total** | **208.01 ms** | **202.04 ms** | **286.30 ms** |
| sensor simulation | 67.38 ms | 67.08 ms | 83.99 ms |

Pipeline throughput **4.8 FPS**; end-to-end with sensor simulation **2.6 FPS**.

## Memory

| representation | size | vs foveated |
| --- | ---: | ---: |
| foveated 2.5D map (233,963 cells, mean 0.10 m) | 27347 KiB | 1.0x |
| uniform 2.5D, 5 cm, 200 m x 200 m | 244.1 MiB | 9.1x |
| uniform 3D, 5 cm, 200 m x 200 m x 9 m | 42.92 GiB | 1646x |

## Segmentation

Accuracy **99.1%**, mIoU **79.5%**, macro F1 **84.0%** over 60 frames.

| class | IoU | precision | recall |
| --- | ---: | ---: | ---: |
| road | 99.8% | 99.8% | 100.0% |
| sidewalk | 99.0% | 99.0% | 100.0% |
| terrain | 98.0% | 99.2% | 98.8% |
| building | 98.6% | 98.6% | 100.0% |
| wall | 25.1% | 99.8% | 25.1% |
| pole | 99.0% | 99.7% | 99.3% |
| vegetation | 97.8% | 99.9% | 97.9% |
| vehicle | 98.6% | 99.4% | 99.2% |
| pedestrian | 0.0% | 0.0% | 0.0% |

### Accuracy vs distance

| range | accuracy | mIoU |
| --- | ---: | ---: |
| 0-10 m | 97.6% | 43.8% |
| 10-20 m | 96.7% | 68.2% |
| 20-30 m | 98.7% | 79.9% |
| 30-40 m | 99.8% | 66.2% |
| 50-100 m | 98.9% | 79.4% |

## Map accuracy vs simulator ground truth

- height MAE **0.145 m**, RMSE **0.627 m**
- height within 0.5 m: **93.9%**
- cell label agreement: **93.8%**
- occupied-obstacle IoU: **42.9%**

## Foveation schedule

| level | cell | range | dense cells | occupied cells |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5 cm | 0-10 m | 160,000 | 70,197 |
| 1 | 10 cm | 10-50 m | 960,000 | 157,098 |
| 2 | 50 cm | 50-100 m | 120,000 | 6,668 |
