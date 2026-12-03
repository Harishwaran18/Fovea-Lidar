"""Model construction and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import ModelConfig
from ..labels import NUM_CLASSES


def build_model(cfg: ModelConfig):
    """Instantiate the configured architecture (torch imported lazily)."""
    from .pointnet import PointNet2Seg, PointNetSeg
    from .sparseconv import SparseConvSeg

    if cfg.arch == "pointnet":
        return PointNetSeg(cfg.in_features, cfg.num_classes, hidden=cfg.hidden)
    if cfg.arch == "pointnet2":
        return PointNet2Seg(cfg.in_features, cfg.num_classes)
    if cfg.arch == "sparseconv":
        return SparseConvSeg(cfg.in_features, cfg.num_classes, voxel_size=cfg.voxel_size)
    raise ValueError(f"architecture {cfg.arch!r} is not a torch model (use 'classical' instead)")


def save_checkpoint(
    path: str | Path,
    model: Any,
    cfg: ModelConfig,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "arch": cfg.arch,
        "in_features": cfg.in_features,
        "num_classes": cfg.num_classes,
        "hidden": cfg.hidden,
        "voxel_size": cfg.voxel_size,
        "metrics": metrics or {},
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[Any, ModelConfig, dict[str, Any]]:
    import torch

    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ModelConfig(
        arch=str(payload.get("arch", "pointnet")),
        in_features=int(payload.get("in_features", 4)),
        num_classes=int(payload.get("num_classes", NUM_CLASSES)),
        hidden=int(payload.get("hidden", 32)),
        voxel_size=float(payload.get("voxel_size", 0.15)),
        device=device,
    )
    model = build_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg, dict(payload.get("metrics", {}))


__all__ = ["build_model", "load_checkpoint", "save_checkpoint"]
