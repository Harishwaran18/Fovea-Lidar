"""Real-time foveated-mapping dashboard (FastAPI + WebSocket).

The server owns the pipeline and the scan source, renders each frame with the
numpy rasteriser and streams ``JSON stats`` + ``PNG frame`` pairs to every
connected browser. Rendering happens in a worker thread so the event loop keeps
serving control requests.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ..config import AppConfig
from ..labels import NAMES, NUM_CLASSES, PALETTE
from ..pipeline import FoveaPipeline
from ..runtime.validation import SensorWatchdog
from ..sim.sources import ScanSource, make_source
from .render import MODES, RenderStyle, encode_png, render_map

STATIC_DIR = Path(__file__).parent / "static"

FOVEATION_PRESETS = {
    "balanced": {"cell_sizes": [0.05, 0.1, 0.5], "radii": [10.0, 50.0, 100.0]},
    "fast": {"cell_sizes": [0.1, 0.5], "radii": [8.0, 100.0]},
    "high": {"cell_sizes": [0.05, 0.1, 0.2, 0.4], "radii": [12.0, 35.0, 65.0, 100.0]},
}


class DashboardState:
    """Mutable runtime state of the dashboard (thread-safe)."""

    def __init__(self, config: AppConfig | None = None, source_factory: Any | None = None) -> None:
        self.config = config or AppConfig()
        self.pipeline = FoveaPipeline(self.config)
        self._source_factory = source_factory
        self.source: ScanSource = self._make_source()
        self.mode = self.config.dashboard.mode
        self.extent = float(self.config.dashboard.extent)
        self.show_rings = bool(self.config.dashboard.show_rings)
        self.fps_target = float(self.config.dashboard.fps)
        self.running = True
        self.frames = 0
        self.lock = threading.Lock()
        self.last_png: bytes | None = None
        self.last_stats: dict[str, Any] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=180)
        self.class_totals = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.started_at = time.time()
        self.runner: Any | None = None
        self.watchdog = SensorWatchdog(timeout_s=float(self.config.source.sensor_timeout_s))

    def _make_source(self) -> ScanSource:
        if self._source_factory is not None:
            return self._source_factory()
        return make_source(self.config.source)

    # ------------------------------------------------------------------ render
    def _style(self, mode: str | None = None, extent: float | None = None) -> RenderStyle:
        db = self.config.dashboard
        return RenderStyle(
            width=db.width,
            height=db.height,
            extent=float(extent if extent is not None else self.extent),
            mode=mode or self.mode,
            show_rings=self.show_rings,
            ego_xy=(float(self.last_stats.get("ego_local", (0.0, 0.0))[0]),
                    float(self.last_stats.get("ego_local", (0.0, 0.0))[1])),
        )

    def _radii(self) -> tuple[float, ...]:
        return tuple(float(r) for r in self.pipeline.map.fov.radii)

    def step(self) -> tuple[bytes, dict[str, Any]]:
        """Advance one frame: read a scan, map it, render it."""
        with self.lock:
            if not self.running:
                return self.last_png or b"", self.last_stats
            scan = self.source.next()
            if scan is None:
                self.source.reset()
                scan = self.source.next()
            if scan is None:  # pragma: no cover - empty source
                raise RuntimeError("scan source produced no frames")
            self.watchdog.mark()
            try:
                result = self.pipeline.process(scan)
            except ValueError:
                # A bad scan is skipped, not fatal: keep the last good frame.
                return self.last_png or b"", self.last_stats
            self.frames += 1
            labels = np.bincount(result.labels, minlength=NUM_CLASSES)[:NUM_CLASSES]
            self.class_totals += labels
            t_render = time.perf_counter()
            image = render_map(result.snapshot, self._style(), self._radii())
            self.last_png = encode_png(image)
            self.last_stats = self._build_stats(result, labels)
            self.last_stats["render_ms"] = round((time.perf_counter() - t_render) * 1000.0, 2)
            self.history.append(
                {"frame": self.frames, "fps": self.last_stats["fps"], "ms": self.last_stats["frame_ms"]}
            )
            return self.last_png, self.last_stats

    def realtime_stats(self) -> dict[str, Any]:
        if self.runner is not None:
            return self.runner.stats()
        watchdog = getattr(self, "watchdog", None)
        stats = self.last_stats
        latency = stats.get("latency", {}).get("total", {})
        p95 = float(latency.get("p95_ms", stats.get("frame_ms", 0.0)))
        return {
            "running": self.running,
            "frames": self.frames,
            "queue_depth": 0,
            "dropped": 0,
            "invalid": int(self.pipeline.rejected_scans),
            "sensor_to_map_ms_p50": float(latency.get("p50_ms", stats.get("frame_ms", 0.0))),
            "sensor_to_map_ms_p95": p95,
            "latency_budget_ms": float(self.config.pipeline.max_latency_ms),
            "within_budget": p95 <= float(self.config.pipeline.max_latency_ms),
            "sensor": watchdog.status() if watchdog is not None else {"stale": False},
            "map": {"cells": int(stats.get("cells", 0))},
        }

    def _build_stats(self, result: Any, labels: np.ndarray) -> dict[str, Any]:
        stats = result.stats
        latency = self.pipeline.profiler.summary()
        return {
            "frame": self.frames,
            "mode": self.mode,
            "extent": self.extent,
            "show_rings": self.show_rings,
            "running": self.running,
            "fps": round(float(stats.get("fps", 0.0)), 1),
            "frame_ms": round(float(stats.get("frame_ms", 0.0)), 2),
            "segmentation_ms": round(float(stats.get("segmentation_ms", 0.0)), 2),
            "mapping_ms": round(float(stats.get("mapping_ms", 0.0)), 2),
            "render_ms": 0.0,
            "points": int(stats.get("points", 0)),
            "cells": int(stats.get("n_cells", 0)),
            "cells_per_level": [int(v) for v in stats.get("cells_per_level", [])],
            "mean_cell_size_m": round(float(stats.get("mean_cell_size_m", 0.0)), 3),
            "memory_kib": round(float(stats.get("memory_bytes", 0)) / 1024.0, 1),
            "uniform_mib": round(float(stats.get("uniform_bytes", 0)) / 1048576.0, 1),
            "voxel_gib": round(float(stats.get("voxel3d_bytes", 0)) / 1073741824.0, 2),
            "compression_vs_uniform": round(float(stats.get("compression_vs_uniform", 0.0)), 1),
            "compression_vs_voxel3d": round(float(stats.get("compression_vs_voxel3d", 0.0)), 0),
            "confidence": round(float(stats.get("mean_confidence", 0.0)), 3),
            "obstacle_cells": int(stats.get("obstacle_cells", 0)),
            "drivable_cells": int(stats.get("drivable_cells", 0)),
            "dynamic_cells": int(stats.get("dynamic_cells", 0)),
            "classes": labels.tolist(),
            "segmenter": stats.get("segmenter", "-"),
            "ego_local": [round(float(v), 2) for v in stats.get("ego_local", (0.0, 0.0))],
            "latency": latency,
            "source": getattr(self.source, "metadata", {}),
        }

    def render_current(self, mode: str | None = None, extent: float | None = None) -> bytes:
        with self.lock:
            snapshot = self.pipeline.last_result.snapshot if self.pipeline.last_result else None
            style = self._style(mode, extent)
            if snapshot is None:
                snapshot = self.pipeline.map.snapshot()
            return encode_png(render_map(snapshot, style, self._radii()))

    def control(self, action: str, value: Any = None) -> dict[str, Any]:
        with self.lock:
            if action == "pause":
                self.running = False
            elif action == "resume":
                self.running = True
            elif action == "toggle":
                self.running = not self.running
            elif action == "mode":
                if value not in MODES:
                    raise HTTPException(status_code=400, detail=f"unknown mode {value!r}")
                self.mode = str(value)
            elif action == "extent":
                self.extent = float(np.clip(float(value), 10.0, 120.0))
            elif action == "rings":
                self.show_rings = bool(value)
            elif action == "reset":
                self.pipeline.reset()
                self.source.reset()
                self.frames = 0
                self.class_totals[:] = 0
                self.last_png = None
                self.history.clear()
            elif action == "segmenter":
                from ..model.segmenter import ClassicalSegmenter, TorchSegmenter

                if value == "classical":
                    self.pipeline.set_segmenter(ClassicalSegmenter())
                elif value == "torch" and self.config.model.checkpoint:
                    self.pipeline.set_segmenter(
                        TorchSegmenter.from_checkpoint(self.config.model.checkpoint, max_points=self.config.model.max_points)
                    )
            elif action == "foveation":
                preset = FOVEATION_PRESETS.get(str(value))
                if preset is None:
                    raise HTTPException(status_code=400, detail=f"unknown preset {value!r}")
                from ..config import FoveationConfig
                from ..grid.foveation import FoveationLevels

                fov = FoveationLevels(
                    FoveationConfig(
                        cell_sizes=tuple(preset["cell_sizes"]), radii=tuple(preset["radii"])
                    )
                )
                self.pipeline.map.fov = fov
                self.pipeline._max_range = fov.max_range  # noqa: SLF001 - runtime tuning
                self.pipeline.map.reset()
            else:
                raise HTTPException(status_code=400, detail=f"unknown action {action!r}")
            stats = self.last_stats.copy()
            stats.update({"mode": self.mode, "extent": self.extent, "running": self.running, "show_rings": self.show_rings})
            return stats


class Broadcaster:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def send(self, websocket: WebSocket, stats: dict[str, Any], png: bytes) -> None:
        await websocket.send_text(json.dumps(stats))
        await websocket.send_bytes(png)

    async def broadcast(self, stats: dict[str, Any], png: bytes) -> None:
        dead = []
        for client in list(self.clients):
            try:
                await self.send(client, stats, png)
            except Exception:  # noqa: BLE001 - client went away
                dead.append(client)
        for client in dead:
            self.clients.discard(client)


def create_app(
    config: AppConfig | None = None,
    state: DashboardState | None = None,
    start_loop: bool = True,
) -> FastAPI:
    cfg = config or AppConfig()
    state = state or DashboardState(cfg)
    broadcaster = Broadcaster()
    app = FastAPI(title="Fovea-Lidar", version="1.0.0")
    app.state.dashboard = state
    app.state.broadcaster = broadcaster

    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return index_html

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        realtime = state.realtime_stats()
        sensor = realtime.get("sensor", {})
        cells = int(realtime.get("map", {}).get("cells", state.last_stats.get("cells", 0)))
        stale = bool(sensor.get("stale", False))
        healthy = not stale and cells > 0
        body = {
            "status": "ok" if healthy else ("stale" if stale else "empty"),
            "frames": state.frames,
            "uptime_s": round(time.time() - state.started_at, 1),
            "cells": cells,
            "queue_depth": int(realtime.get("queue_depth", 0)),
            "dropped": int(realtime.get("dropped", 0)),
            "invalid": int(realtime.get("invalid", 0)),
            "sensor_to_map_ms_p95": realtime.get("sensor_to_map_ms_p95", 0.0),
            "latency_budget_ms": realtime.get("latency_budget_ms", state.config.pipeline.max_latency_ms),
            "within_budget": bool(realtime.get("within_budget", True)),
            "sensor": sensor,
        }
        return JSONResponse(body, status_code=200 if healthy else 503)

    @app.get("/api/realtime")
    def api_realtime() -> JSONResponse:
        return JSONResponse(state.realtime_stats())

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        return {
            "modes": list(MODES),
            "classes": [{"id": i, "name": NAMES[i], "color": PALETTE[i].tolist()} for i in range(NUM_CLASSES)],
            "foveation": state.pipeline.map.fov.to_dict(),
            "presets": FOVEATION_PRESETS,
            "dashboard": {
                "fps": cfg.dashboard.fps,
                "extent": state.extent,
                "mode": state.mode,
                "width": cfg.dashboard.width,
                "height": cfg.dashboard.height,
            },
            "model": {"arch": cfg.model.arch, "checkpoint": cfg.model.checkpoint},
            "source": getattr(state.source, "metadata", {}),
        }

    @app.get("/api/stats")
    def api_stats() -> JSONResponse:
        if not state.last_stats:
            state.step()
        return JSONResponse(state.last_stats)

    @app.get("/api/history")
    def api_history() -> list[dict[str, Any]]:
        return list(state.history)

    @app.get("/api/snapshot.png")
    def api_snapshot(mode: str | None = None, extent: float | None = None) -> Response:
        if not state.last_stats:
            state.step()
        png = state.render_current(mode, extent)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/control")
    async def api_control(payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action")
        if not action:
            raise HTTPException(status_code=400, detail="missing action")
        stats = state.control(str(action), payload.get("value"))
        await broadcaster.broadcast(stats, state.last_png or b"")
        return stats

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        broadcaster.clients.add(websocket)
        try:
            if state.last_png is None:
                png, stats = await asyncio.get_running_loop().run_in_executor(None, state.step)
            else:
                png, stats = state.last_png, state.last_stats
            await broadcaster.send(websocket, stats, png)
            while True:
                message = await websocket.receive_text()
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if "action-human" in payload:  # pragma: no cover - defensive
                    continue
                if payload.get("action"):
                    stats_update = state.control(str(payload["action"]), payload.get("value"))
                    await broadcaster.send(websocket, stats_update, state.last_png or b"")
        except WebSocketDisconnect:
            pass
        finally:
            broadcaster.clients.discard(websocket)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fovea-frame")

    async def frame_loop() -> None:
        loop = asyncio.get_running_loop()
        while True:
            started = time.perf_counter()
            try:
                png, stats = await loop.run_in_executor(executor, state.step)
                if broadcaster.clients and png:
                    await broadcaster.broadcast(stats, png)
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                stats = {"frame": state.frames, "error": repr(exc)}
                for client in list(broadcaster.clients):
                    try:
                        await client.send_text(json.dumps(stats))
                    except Exception:  # noqa: BLE001
                        broadcaster.clients.discard(client)
            elapsed = time.perf_counter() - started
            await asyncio.sleep(max(0.0, 1.0 / state.fps_target - elapsed))

    if start_loop:

        @app.on_event("startup")
        async def _startup() -> None:  # pragma: no cover - lifecycle
            app.state.task = asyncio.create_task(frame_loop())

        @app.on_event("shutdown")
        async def _shutdown() -> None:  # pragma: no cover - lifecycle
            task = getattr(app.state, "task", None)
            if task is not None:
                task.cancel()
            executor.shutdown(wait=False)

    return app


def run(host: str = "0.0.0.0", port: int = 8000, config: AppConfig | None = None) -> None:  # pragma: no cover
    import uvicorn

    app = create_app(config)
    uvicorn.run(app, host=host, port=port, log_level="info")


__all__ = ["DashboardState", "create_app", "run"]
