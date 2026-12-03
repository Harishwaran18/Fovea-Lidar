"""Training / evaluation loops shared by the CLI and the notebooks."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ModelConfig, TrainConfig
from ..labels import NUM_CLASSES
from ..metrics import ConfusionMatrix
from .dataset import SyntheticSegDataset
from .factory import build_model, save_checkpoint
from .losses import SegmentationLoss


def _tensors(batch: dict[str, Any], device: str) -> tuple[Any, Any]:
    import torch

    feats, labels = batch["feats"], batch["labels"]
    if not isinstance(feats, torch.Tensor):
        feats = torch.from_numpy(np.asarray(feats))
    if not isinstance(labels, torch.Tensor):
        labels = torch.from_numpy(np.asarray(labels))
    return feats.float().to(device), labels.long().to(device)


def evaluate(
    model: Any,
    loader: Any,
    device: str = "cpu",
    num_classes: int = NUM_CLASSES,
    max_batches: int | None = None,
) -> dict[str, Any]:
    import torch

    model.eval()
    criterion = SegmentationLoss(num_classes)
    cm = ConfusionMatrix(num_classes)
    total_loss, seen = 0.0, 0
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            feats, labels = _tensors(batch, device)
            logits = model(feats)
            loss = criterion(logits, labels)
            total_loss += float(loss) * len(feats)
            seen += len(feats)
            cm.update(logits.argmax(dim=-1).cpu().numpy(), labels.cpu().numpy())
    return {
        "loss": total_loss / max(seen, 1),
        "miou": cm.miou(),
        "accuracy": cm.accuracy(),
        "classes": cm.per_class(),
    }


def train_model(
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    out_dir: str | Path = "artifacts/checkpoints",
    log: Callable[[str], None] = print,
    device: str | None = None,
) -> dict[str, Any]:
    """Train a segmentation model on the synthetic city and persist the best."""
    import torch
    from torch.utils.data import DataLoader

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(train_cfg.seed)

    log(f"building datasets ({train_cfg.frames} train / {train_cfg.val_frames} val frames)")
    t0 = time.perf_counter()
    train_ds = SyntheticSegDataset(
        train_cfg, n_frames=train_cfg.frames, seed=train_cfg.seed, cache_dir=out_dir / "cache"
    )
    val_ds = SyntheticSegDataset(
        train_cfg,
        n_frames=train_cfg.val_frames,
        seed=train_cfg.seed + 101,
        cache_dir=out_dir / "cache",
        augment=False,
    )
    log(f"datasets ready in {time.perf_counter() - t0:.1f}s ({len(train_ds)} / {len(val_ds)} frames)")

    train_loader: DataLoader = DataLoader(
        train_ds,  # type: ignore[arg-type]
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        drop_last=False,
    )
    val_loader: DataLoader = DataLoader(
        val_ds,  # type: ignore[arg-type]
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model={model_cfg.arch} params={n_params:,} device={device}")

    criterion = SegmentationLoss(model_cfg.num_classes)
    optim = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(train_cfg.epochs, 1))

    history: list[dict[str, Any]] = []
    best_miou = -1.0
    best_path = out_dir / f"best_{model_cfg.arch}.pt"
    patience = 4
    since_improved = 0

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        epoch_loss, seen = 0.0, 0
        epoch_start = time.perf_counter()
        for step, batch in enumerate(train_loader):
            feats, labels = _tensors(batch, device)
            logits = model(feats)
            loss = criterion(logits, labels)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            epoch_loss += loss.detach().item() * len(feats)
            seen += len(feats)
            if step % 20 == 0 and step:
                log(f"  epoch {epoch} step {step} loss {loss.detach().item():.4f}")
        sched.step()
        entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(seen, 1),
            "lr": float(optim.param_groups[0]["lr"]),
            "seconds": round(time.perf_counter() - epoch_start, 1),
        }
        if epoch % train_cfg.val_every == 0 or epoch == train_cfg.epochs:
            metrics = evaluate(model, val_loader, device)
            entry.update({"val_loss": metrics["loss"], "val_miou": metrics["miou"], "val_acc": metrics["accuracy"]})
            if metrics["miou"] > best_miou:
                best_miou = metrics["miou"]
                since_improved = 0
                save_checkpoint(
                    best_path,
                    model,
                    model_cfg,
                    metrics={"miou": metrics["miou"], "accuracy": metrics["accuracy"], "classes": metrics["classes"]},
                    extra={"epoch": epoch, "train_config": train_cfg.__dict__},
                )
                log(f"  epoch {epoch}: new best val mIoU {best_miou:.4f} -> {best_path.name}")
            else:
                since_improved += 1
        history.append(entry)
        log(
            f"epoch {epoch}/{train_cfg.epochs} loss={entry['train_loss']:.4f}"
            + (f" val_miou={entry.get('val_miou', float('nan')):.4f}" if "val_miou" in entry else "")
        )
        if since_improved >= patience and epoch >= train_cfg.val_every * patience:
            log("early stopping: no improvement")
            break

    last_path = out_dir / f"last_{model_cfg.arch}.pt"
    save_checkpoint(last_path, model, model_cfg, metrics={"miou": best_miou}, extra={"history": history})
    result = {
        "history": history,
        "best_miou": best_miou,
        "params": n_params,
        "checkpoint": str(best_path),
        "device": device,
        "train_frames": len(train_ds),
        "val_frames": len(val_ds),
    }
    (out_dir / f"history_{model_cfg.arch}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(f"training complete, best mIoU {best_miou:.4f}")
    return result


__all__ = ["evaluate", "train_model"]
