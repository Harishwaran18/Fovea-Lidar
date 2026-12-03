"""Real-time runner with bounded queues, backpressure and telemetry.

Three concerns run independently:

* ingest reads the source at the sensor rate and validates scans,
* mapping fuses the newest valid scan (dropping stale backlog),
* publishing/render callbacks are invoked from the mapping thread at their own
  rate, so a slow consumer cannot grow latency.

The runner is intentionally thread-based and dependency-free; a ROS 2 node can
wrap it without changing the core.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AppConfig
from ..io.replay import ReplayWriter
from ..pipeline import FoveaPipeline, FrameResult
from ..sim.sources import ScanSource, make_source
from ..types import Scan
from .publishers import Publisher, make_publishers
from .validation import InvalidScanError, SensorWatchdog, validate_scan


class RealtimeRunner:
    """Bounded-latency scan -> map loop."""

    def __init__(
        self,
        config: AppConfig | None = None,
        source: ScanSource | None = None,
        pipeline: FoveaPipeline | None = None,
        publishers: list[Publisher] | None = None,
        record_path: str | Path | None = None,
        record_flush_every: int = 30,
        on_result: Callable[[FrameResult], None] | None = None,
        on_render: Callable[[FrameResult], None] | None = None,
        target_hz: float | None = None,
        log_every_s: float = 0.0,
        render_hz: float = 0.0,
    ) -> None:
        self.config = config or AppConfig()
        self.source = source or make_source(self.config.source)
        self.pipeline = pipeline or FoveaPipeline(self.config)
        self.publishers = list(publishers) if publishers is not None else make_publishers(self.config.output)
        self.on_result = on_result
        self.on_render = on_render
        self.target_hz = float(target_hz or self.config.pipeline.target_hz)
        self.log_every_s = max(0.0, float(log_every_s))
        self.render_hz = max(0.0, float(render_hz))
        self.record_path = Path(record_path) if record_path else None
        self.record_flush_every = max(1, int(record_flush_every))
        self.recorder = ReplayWriter() if self.record_path else None

        self._queue: deque[tuple[Scan, float]] = deque(maxlen=int(self.config.pipeline.queue_size))
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._input_times: deque[float] = deque(maxlen=256)
        self._process_times: deque[float] = deque(maxlen=256)
        self._latencies_ms: deque[float] = deque(maxlen=512)
        self._scan_ages_ms: deque[float] = deque(maxlen=512)
        self._last_timestamp: float | None = None
        self._last_scan_age_ms = 0.0
        self._started_at: float | None = None

        self.input_count = 0
        self.processed = 0
        self.dropped = 0
        self.invalid = 0
        self.publish_count = 0
        self.watchdog = SensorWatchdog(self.config.source.sensor_timeout_s)
        self.last_result: FrameResult | None = None
        self.last_error: str | None = None

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> RealtimeRunner:
        if self._threads:
            return self
        self._stop.clear()
        self._started_at = time.monotonic()
        self._threads = [
            threading.Thread(target=self._ingest_loop, name="fovea-ingest", daemon=True),
            threading.Thread(target=self._map_loop, name="fovea-map", daemon=True),
        ]
        if self.on_render is not None and self.render_hz > 0:
            self._threads.append(
                threading.Thread(target=self._render_loop, name="fovea-render", daemon=True)
            )
        for thread in self._threads:
            thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads = []
        if self.recorder is not None and self.record_path is not None and len(self.recorder):
            self.recorder.save(self.record_path)
        for publisher in self.publishers:
            with suppress(Exception):
                publisher.close()
        self.publishers = []
        with suppress(Exception):
            self.source.close()

    def run(self, max_frames: int | None = None, duration_s: float | None = None) -> dict[str, Any]:
        """Start, block until the frame/duration budget, then stop."""
        self.start()
        deadline = time.monotonic() + duration_s if duration_s is not None else None
        next_log = time.monotonic() + self.log_every_s if self.log_every_s else float("inf")
        try:
            while not self._stop.is_set():
                if max_frames is not None and self.processed >= max_frames:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                now = time.monotonic()
                if now >= next_log:
                    print(json.dumps(self.stats()), flush=True)
                    next_log = now + self.log_every_s
                time.sleep(0.01)
        finally:
            self.stop()
        return self.stats()

    # ------------------------------------------------------------------ threads
    def _ingest_loop(self) -> None:
        period = 1.0 / self.target_hz if self.target_hz > 0 else 0.0
        next_tick = time.monotonic()
        while not self._stop.is_set():
            try:
                scan = self.source.next()
            except Exception as exc:  # noqa: BLE001 - a source failure is not fatal
                self.last_error = f"source: {exc!r}"
                time.sleep(0.05)
                continue
            if scan is None:
                if self._source_exhausted():
                    break
                time.sleep(min(0.01, period) if period else 0.001)
                continue
            received = time.monotonic()
            self.input_count += 1
            self._input_times.append(received)
            reason = validate_scan(
                scan, self.config.pipeline, self.config.source, self._last_timestamp
            )
            if reason is not None:
                self.invalid += 1
                self.last_error = reason
            else:
                if scan.timestamp > 0.0:
                    self._last_timestamp = float(scan.timestamp)
                self.watchdog.mark()
                maxlen = self._queue.maxlen or 0
                with self._cond:
                    if len(self._queue) >= maxlen:
                        if self.config.pipeline.drop_oldest:
                            self._queue.popleft()
                            self.dropped += 1
                        else:
                            self.dropped += 1
                            scan = None
                    if scan is not None:
                        self._queue.append((scan, received))
                        self._cond.notify_all()
            if period:
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    next_tick = time.monotonic()

    def _map_loop(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                while not self._queue and not self._stop.is_set():
                    self._cond.wait(timeout=0.1)
                if self._stop.is_set():
                    break
                if self.config.pipeline.drop_oldest and len(self._queue) > 1:
                    # Latest-wins: the backlog is stale by definition.
                    scan, received = self._queue.pop()
                    self.dropped += len(self._queue)
                    self._queue.clear()
                else:
                    scan, received = self._queue.popleft()
            started = time.monotonic()
            try:
                result = self.pipeline.process(scan)
            except InvalidScanError as exc:
                self.invalid += 1
                self.last_error = str(exc)
                continue
            except Exception as exc:  # noqa: BLE001 - keep the mapping thread alive
                self.last_error = f"pipeline: {exc!r}"
                continue
            finished = time.monotonic()
            self.processed += 1
            self._process_times.append(finished)
            self._latencies_ms.append((finished - received) * 1000.0)
            self._last_scan_age_ms = (started - received) * 1000.0
            self._scan_ages_ms.append(self._last_scan_age_ms)
            self.last_result = result
            if self.recorder is not None:
                self.recorder.append(scan)
                if self.record_path is not None and self.processed % self.record_flush_every == 0:
                    self.recorder.save(self.record_path)
            for publisher in self.publishers:
                try:
                    publisher.publish(result.snapshot)
                    self.publish_count += 1
                except Exception as exc:  # noqa: BLE001 - publishing must not stall mapping
                    self.last_error = f"publisher: {exc!r}"
            if self.on_result is not None:
                try:
                    self.on_result(result)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"callback: {exc!r}"
            if self.on_render is not None and self.render_hz <= 0:
                try:
                    self.on_render(result)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"render: {exc!r}"

    def _render_loop(self) -> None:
        period = 1.0 / self.render_hz if self.render_hz > 0 else 0.0
        while not self._stop.is_set():
            result = self.last_result
            if result is not None and self.on_render is not None:
                try:
                    self.on_render(result)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"render: {exc!r}"
            if period:
                self._stop.wait(period)

    def _source_exhausted(self) -> bool:
        frames = getattr(getattr(self.source, "cfg", None), "frames", 0)
        return bool(frames and self.input_count >= int(frames))

    # -------------------------------------------------------------------- stats
    @staticmethod
    def _rate(times: deque[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        return float((len(times) - 1) / span) if span > 0 else 0.0

    @staticmethod
    def _percentile(values: deque[float], q: float) -> float:
        return float(np.percentile(np.asarray(values), q)) if values else 0.0

    def stats(self) -> dict[str, Any]:
        latency_p50 = self._percentile(self._latencies_ms, 50)
        latency_p95 = self._percentile(self._latencies_ms, 95)
        queue_depth = len(self._queue)
        return {
            "running": bool(self._threads) and not self._stop.is_set(),
            "uptime_s": round(time.monotonic() - self._started_at, 2) if self._started_at else 0.0,
            "input_hz": round(self._rate(self._input_times), 2),
            "process_hz": round(self._rate(self._process_times), 2),
            "queue_depth": queue_depth,
            "queue_size": int(self._queue.maxlen or 0),
            "dropped": int(self.dropped),
            "invalid": int(self.invalid),
            "input_count": int(self.input_count),
            "processed": int(self.processed),
            "published": int(self.publish_count),
            "scan_age_ms": round(self._last_scan_age_ms, 2),
            "scan_age_p95_ms": round(self._percentile(self._scan_ages_ms, 95), 2),
            "sensor_to_map_ms_p50": round(latency_p50, 2),
            "sensor_to_map_ms_p95": round(latency_p95, 2),
            "latency_budget_ms": float(self.config.pipeline.max_latency_ms),
            "within_budget": latency_p95 <= float(self.config.pipeline.max_latency_ms) if self._latencies_ms else True,
            "sensor": self.watchdog.status(),
            "segmenter": type(self.pipeline.segmenter).__name__,
            "segmenter_probe_ms": self.pipeline.segmenter_probe_ms,
            "segmenter_error": self.pipeline.segmenter_error,
            "map": {
                "cells": self.last_result.snapshot.n_cells if self.last_result else 0,
                "origin": list(self.last_result.snapshot.origin) if self.last_result else [0.0, 0.0],
                "memory_bytes": self.last_result.snapshot.nbytes if self.last_result else 0,
            },
            "last_error": self.last_error,
            "recording": str(self.record_path) if self.record_path else None,
        }

    def telemetry_line(self) -> str:
        """One structured JSON line per second for log shippers."""
        return json.dumps({"event": "realtime", **self.stats()}, separators=(",", ":"))


__all__ = ["RealtimeRunner"]
