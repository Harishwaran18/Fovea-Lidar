"""Export trained checkpoints to ONNX for ONNX Runtime / TensorRT inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def export_onnx(
    checkpoint: str | Path,
    out: str | Path,
    max_points: int | None = None,
    opset: int = 17,
    device: str = "cpu",
) -> Path:
    """Export a PointNet/PointNet++ checkpoint with a dynamic point axis."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("exporting ONNX needs torch; install the [torch] extra") from exc
    from .factory import load_checkpoint

    model, cfg, _ = load_checkpoint(str(checkpoint), device)
    model = model.to(device).eval()
    n_points = int(max_points or cfg.max_points)
    dummy = torch.zeros(1, n_points, int(cfg.in_features), dtype=torch.float32, device=device)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,  # type: ignore[arg-type]
            str(out_path),
            input_names=["points"],
            output_names=["logits"],
            dynamic_axes={"points": {0: "batch", 1: "n"}, "logits": {0: "batch", 1: "n"}},
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
    return out_path


def onnx_metadata(path: str | Path) -> dict[str, Any]:
    """Return input/output shapes without loading a runtime."""
    try:
        import onnx
    except ImportError:  # pragma: no cover - optional dependency
        return {"path": str(path)}
    model = onnx.load(str(path))
    return {
        "path": str(path),
        "inputs": [
            [dim.dim_value or dim.dim_param for dim in tensor.type.tensor_type.shape.dim]
            for tensor in model.graph.input
        ],
        "outputs": [
            [dim.dim_value or dim.dim_param for dim in tensor.type.tensor_type.shape.dim]
            for tensor in model.graph.output
        ],
    }


def numpy_batch(cloud: np.ndarray, max_points: int) -> np.ndarray:
    """Pad/truncate a ``(N, 4)`` feature array to a fixed ONNX batch."""
    arr = np.asarray(cloud, dtype=np.float32)
    out = np.zeros((1, max_points, arr.shape[1]), dtype=np.float32)
    n = min(len(arr), max_points)
    out[0, :n] = arr[:n]
    return out


__all__ = ["export_onnx", "numpy_batch", "onnx_metadata"]
