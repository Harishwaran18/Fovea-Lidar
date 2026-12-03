from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fovea_lidar.config import AppConfig  # noqa: E402
from fovea_lidar.viz.dashboard import DashboardState, create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    cfg = AppConfig().replace(
        **{
            "source.beams": 12,
            "source.azimuth_bins": 128,
            "dashboard.width": 160,
            "dashboard.height": 160,
            "dashboard.extent": 50.0,
        }
    )
    app = create_app(cfg, start_loop=False)
    with TestClient(app) as test_client:
        yield test_client


def test_state_step_produces_frame(client):
    state: DashboardState = client.app.state.dashboard
    png, stats = state.step()
    assert png.startswith(b"\x89PNG")
    assert stats["cells"] > 0
    assert stats["fps"] > 0
    assert len(stats["classes"]) == 10


def test_healthz(client):
    response = client.get("/healthz")
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["cells"] > 0
    assert body["frames"] >= 0


def test_healthz_empty_map_is_503():
    app = create_app(AppConfig(), start_loop=False)
    with TestClient(app) as test_client:
        response = test_client.get("/healthz")
    assert response.status_code == 503
    assert response.json()["status"] in {"empty", "stale"}


def test_config_endpoint(client):
    body = client.get("/api/config").json()
    assert "semantic" in body["modes"]
    assert len(body["classes"]) == 10
    assert body["foveation"]["max_range"] == 100.0
    assert "balanced" in body["presets"]


def test_snapshot_png(client):
    response = client.get("/api/snapshot.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
    for mode in ("elevation", "traversability", "density"):
        assert client.get(f"/api/snapshot.png?mode={mode}&extent=30").status_code == 200


def test_stats_endpoint(client):
    stats = client.get("/api/stats").json()
    for key in ("cells", "fps", "memory_kib", "cells_per_level", "compression_vs_uniform"):
        assert key in stats
    assert stats["memory_kib"] > 0


def test_controls(client):
    assert client.post("/api/control", json={"action": "mode", "value": "dynamic"}).json()["mode"] == "dynamic"
    assert client.post("/api/control", json={"action": "extent", "value": 25}).json()["extent"] == 25.0
    assert client.post("/api/control", json={"action": "pause"}).json()["running"] is False
    assert client.post("/api/control", json={"action": "resume"}).json()["running"] is True
    assert client.post("/api/control", json={"action": "foveation", "value": "fast"}).status_code == 200
    assert client.post("/api/control", json={"action": "bogus"}).status_code == 400
    assert client.post("/api/control", json={}).status_code == 400
    assert client.post("/api/control", json={"action": "reset"}).status_code == 200


def test_websocket_pushes_frame_and_png(client):
    with client.websocket_connect("/ws") as ws:
        stats = json.loads(ws.receive_text())
        assert "cells" in stats
        png = ws.receive_bytes()
        assert png.startswith(b"\x89PNG")


def test_index_html_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Fovea-Lidar" in response.text
    assert "WebSocket" in response.text
