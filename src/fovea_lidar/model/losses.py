"""Segmentation losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..labels import CLASS_WEIGHTS, IGNORE_INDEX


class SegmentationLoss(nn.Module):
    """Class-weighted cross entropy with optional focal modulation."""

    def __init__(
        self,
        num_classes: int,
        weights: tuple[float, ...] | None = None,
        ignore_index: int = IGNORE_INDEX,
        label_smoothing: float = 0.02,
        focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        w = torch.tensor(weights if weights is not None else CLASS_WEIGHTS, dtype=torch.float32)
        if len(w) != num_classes:
            w = torch.ones(num_classes)
        self.register_buffer("weight", w)
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.reshape(-1, logits.shape[-1])
        target = target.reshape(-1)
        valid = target != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        logits, target = logits[valid], target[valid]
        log_prob = F.log_softmax(logits, dim=-1)
        nll = -log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        if self.focal_gamma > 0:
            prob = log_prob.exp().gather(1, target.unsqueeze(1)).squeeze(1)
            nll = nll * (1.0 - prob).pow(self.focal_gamma)
        if self.label_smoothing > 0:
            smooth = -log_prob.mean(dim=-1)
            nll = (1 - self.label_smoothing) * nll + self.label_smoothing * smooth
        weight = torch.as_tensor(self.weight, device=logits.device)[target]
        return (nll * weight).sum() / weight.sum().clamp_min(1e-6)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1.0) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    onehot = F.one_hot(target.clamp(0, num_classes - 1), num_classes).to(probs.dtype)
    dims = (0, 1)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    return 1.0 - ((2 * inter + eps) / (union + eps)).mean()


__all__ = ["SegmentationLoss", "dice_loss"]
