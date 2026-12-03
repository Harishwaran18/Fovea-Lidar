from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.config import ModelConfig
from fovea_lidar.types import PointCloud


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from fovea_lidar.model.export import export_onnx, onnx_metadata
    from fovea_lidar.model.factory import build_model, save_checkpoint
    from fovea_lidar.model.segmenter import OnnxSegmenter, TorchSegmenter

    cfg = ModelConfig(arch="pointnet", hidden=8, max_points=64)
    model = build_model(cfg)
    checkpoint = save_checkpoint(tmp_path / "tiny.pt", model, cfg)
    onnx_path = export_onnx(checkpoint, tmp_path / "tiny.onnx", max_points=64)
    assert onnx_metadata(onnx_path)["inputs"][0][1] == "n"

    rng = np.random.default_rng(1)
    cloud = PointCloud(
        rng.uniform(-10, 10, (50, 3)).astype(np.float32),
        intensity=rng.random(50).astype(np.float32),
    )
    onnx_segmenter = OnnxSegmenter(onnx_path, max_points=64)
    torch_segmenter = TorchSegmenter.from_checkpoint(checkpoint, device="cpu", max_points=64)
    probs = onnx_segmenter.predict_proba(cloud)
    reference = torch_segmenter.predict_proba(cloud)
    assert np.allclose(probs, reference, atol=1e-4)
    assert np.array_equal(onnx_segmenter.predict(cloud), torch_segmenter.predict(cloud))


def test_onnx_unknown_format_raises():
    from fovea_lidar.grid.elevation import MapSnapshot

    snapshot = MapSnapshot(frame_index=0, arrays={}, origin=(0.0, 0.0))
    with pytest.raises(ValueError):
        snapshot.to_payload("bogus")
