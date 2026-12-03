"""Inference wrappers: torch models with voxel propagation, and the classical baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..config import ModelConfig
from ..geometry import hash_voxels, voxel_subsample_indices
from ..labels import NUM_CLASSES
from ..types import PointCloud
from .classical import segment_classical


@runtime_checkable
class Segmenter(Protocol):
    name: str

    def predict(self, cloud: PointCloud) -> np.ndarray: ...


class ClassicalSegmenter:
    """Rule-based baseline (see :mod:`fovea_lidar.model.classical`)."""

    name = "classical"

    def predict(self, cloud: PointCloud) -> np.ndarray:
        return segment_classical(cloud)

    def predict_proba(self, cloud: PointCloud) -> np.ndarray | None:
        return None


def _voxel_keys(xyz: np.ndarray, size: float) -> np.ndarray:
    ijk = np.floor(np.asarray(xyz, dtype=np.float64) / size).astype(np.int64)
    return hash_voxels(ijk[:, 0], ijk[:, 1], ijk[:, 2])


class TorchSegmenter:
    """Wraps a trained network; subsamples dense sweeps and propagates labels."""

    name = "torch"

    def __init__(
        self,
        model: Any,
        device: str = "cpu",
        max_points: int = 65536,
        num_classes: int = NUM_CLASSES,
        normalize: bool = True,
        voxel_size: float = 0.10,
    ) -> None:
        import torch

        self.torch = torch
        self.model = model.to(device).eval()
        self.device = device
        self.max_points = int(max_points)
        self.num_classes = int(num_classes)
        self.normalize = normalize
        self.voxel_size = float(voxel_size)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str = "auto", max_points: int = 65536
    ) -> TorchSegmenter:
        import torch

        from .factory import load_checkpoint

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model, cfg, _ = load_checkpoint(path, device)
        return cls(model, device, max_points=max_points, num_classes=cfg.num_classes)

    def _forward(self, feats: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            tensor = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).to(self.device)
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            logits = self.model(tensor)
            return logits.squeeze(0).float().cpu().numpy()

    def predict_proba(self, cloud: PointCloud) -> np.ndarray:
        n = len(cloud)
        if n == 0:
            return np.zeros((0, self.num_classes), np.float32)
        if n <= self.max_points:
            feats = cloud.features(normalize=self.normalize)
            logits = self._forward(feats)
            return _softmax(logits)

        idx, size = voxel_subsample_indices(cloud.xyz, self.max_points)
        sub = PointCloud(
            cloud.xyz[idx],
            intensity=None if cloud.intensity is None else cloud.intensity[idx],
        )
        probs_sub = _softmax(self._forward(sub.features(normalize=self.normalize)))
        keys_all = _voxel_keys(cloud.xyz, size)
        keys_sub = keys_all[idx]
        order = np.argsort(keys_sub)
        sorted_keys = keys_sub[order]
        pos = np.clip(np.searchsorted(sorted_keys, keys_all), 0, len(sorted_keys) - 1)
        match = sorted_keys[pos] == keys_all
        out = np.zeros((n, self.num_classes), np.float32)
        out[match] = probs_sub[order[pos[match]]]
        if not match.all():
            fallback = probs_sub.mean(axis=0)
            out[~match] = fallback
        return out

    def predict(self, cloud: PointCloud) -> np.ndarray:
        return self.predict_proba(cloud).argmax(axis=1).astype(np.uint8)


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)


class OnnxSegmenter:
    """ONNX Runtime inference with the same voxel propagation as the torch path."""

    name = "onnx"

    def __init__(
        self,
        path: str | Path,
        provider: str = "auto",
        max_points: int = 65536,
        num_classes: int = NUM_CLASSES,
        normalize: bool = True,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("OnnxSegmenter needs onnxruntime; install the [onnx] extra") from exc
        self.path = str(path)
        self.max_points = int(max_points)
        self.num_classes = int(num_classes)
        self.normalize = normalize
        self.providers = self._select_providers(ort, provider)
        self.session = ort.InferenceSession(self.path, providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _select_providers(ort: Any, requested: str) -> list[str]:
        available = list(ort.get_available_providers())
        if requested != "auto":
            if requested not in available:
                raise ValueError(f"ONNX provider {requested!r} unavailable; have {available}")
            return [requested]
        for candidate in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"):
            if candidate in available:
                return [candidate]
        return ["CPUExecutionProvider"]

    def _forward(self, feats: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(feats[: self.max_points][None], dtype=np.float32)
        logits = self.session.run(None, {self.input_name: batch})[0]
        return np.asarray(logits, dtype=np.float32).reshape(-1, self.num_classes)

    def predict_proba(self, cloud: PointCloud) -> np.ndarray:
        n = len(cloud)
        if n == 0:
            return np.zeros((0, self.num_classes), np.float32)
        if n <= self.max_points:
            return _softmax(self._forward(cloud.features(normalize=self.normalize)))
        idx, size = voxel_subsample_indices(cloud.xyz, self.max_points)
        sub = PointCloud(
            cloud.xyz[idx],
            intensity=None if cloud.intensity is None else cloud.intensity[idx],
        )
        probs_sub = _softmax(self._forward(sub.features(normalize=self.normalize)))
        keys_all = _voxel_keys(cloud.xyz, size)
        keys_sub = keys_all[idx]
        order = np.argsort(keys_sub)
        sorted_keys = keys_sub[order]
        pos = np.clip(np.searchsorted(sorted_keys, keys_all), 0, len(sorted_keys) - 1)
        match = sorted_keys[pos] == keys_all
        out = np.zeros((n, self.num_classes), np.float32)
        out[match] = probs_sub[order[pos[match]]]
        if not match.all():
            out[~match] = probs_sub.mean(axis=0)
        return out

    def predict(self, cloud: PointCloud) -> np.ndarray:
        return self.predict_proba(cloud).argmax(axis=1).astype(np.uint8)


def make_segmenter(cfg: ModelConfig) -> Segmenter:
    """Build a segmenter from config, falling back to the classical baseline."""
    if cfg.arch == "classical" or not cfg.checkpoint:
        return ClassicalSegmenter()
    if cfg.arch == "onnx" or str(cfg.checkpoint).endswith(".onnx"):
        return OnnxSegmenter(
            cfg.checkpoint,
            provider=cfg.onnx_provider,
            max_points=cfg.max_points,
            num_classes=cfg.num_classes,
        )
    device = cfg.device
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    return TorchSegmenter.from_checkpoint(cfg.checkpoint, device=device, max_points=cfg.max_points)


__all__ = ["ClassicalSegmenter", "OnnxSegmenter", "Segmenter", "TorchSegmenter", "make_segmenter"]
