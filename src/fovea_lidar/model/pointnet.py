"""PointNet and PointNet++ style segmentation backbones (pure PyTorch).

* :class:`PointNetSeg` - permutation-invariant per-point MLP with a global
  max+mean context. ~35k parameters, designed for CPU real-time inference.
* :class:`PointNet2Seg` - hierarchical set abstraction + feature propagation
  (Qi et al., 2017). Heavier, higher accuracy, used for the accuracy benchmark.
"""

from __future__ import annotations

import torch
from torch import nn

from ..labels import NUM_CLASSES


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Furthest point sampling, ``xyz`` is ``(B, N, 3)`` -> ``(B, npoint)``."""
    b, n, _ = xyz.shape
    npoint = min(npoint, n)
    device = xyz.device
    idx = torch.zeros(b, npoint, dtype=torch.long, device=device)
    dist = torch.full((b, n), 1e10, dtype=xyz.dtype, device=device)
    farthest = torch.randint(0, n, (b,), dtype=torch.long, device=device)
    batch = torch.arange(b, device=device)
    for i in range(npoint):
        idx[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        d = ((xyz - centroid) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        farthest = dist.max(dim=1).indices
    return idx


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather ``(B, N, C)`` at ``(B, M)`` or ``(B, M, K)`` indices."""
    device = points.device
    b = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(b, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def ball_query(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Indices of up to ``nsample`` neighbours within ``radius`` (chunked)."""
    b, n, _ = xyz.shape
    m = new_xyz.shape[1]
    out = torch.zeros(b, m, nsample, dtype=torch.long, device=xyz.device)
    chunk = max(1, 65536 // max(n, 1))
    for start in range(0, m, chunk):
        stop = min(m, start + chunk)
        d = torch.cdist(new_xyz[:, start:stop], xyz).reshape(b, stop - start, n)  # (B, c, N)
        k = min(nsample, n)
        d2, idx = torch.topk(d, k, dim=-1, largest=False)
        mask = d2 > radius
        first = idx[:, :, 0:1].expand_as(idx)
        idx = torch.where(mask, first, idx)
        if k < nsample:  # pad by repeating the nearest neighbour
            idx = torch.cat([idx, idx[:, :, :1].expand(b, stop - start, nsample - k)], dim=-1)
        out[:, start:stop] = idx
    return out


class PointNetSeg(nn.Module):
    """Lightweight per-point segmentation network."""

    def __init__(
        self,
        in_features: int = 4,
        num_classes: int = NUM_CLASSES,
        hidden: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c1, c2, c3 = hidden, hidden * 2, hidden * 3
        self.encoder = nn.Sequential(
            nn.Conv1d(in_features, c1, 1),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, c2, 1),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.Conv1d(c2, c3, 1),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(c3 * 3, c2, 1),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(c2, c1, 1),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.transpose(1, 2)
        f = self.encoder(x)
        g = torch.cat([f.max(dim=2, keepdim=True).values, f.mean(dim=2, keepdim=True)], dim=1)
        g = g.expand(-1, -1, f.shape[2])
        out = self.head(torch.cat([f, g], dim=1))
        return out.transpose(1, 2)


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int, radius: float, nsample: int, in_ch: int, mlp: tuple[int, ...]) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        layers: list[nn.Module] = []
        last = in_ch + 3
        for width in mlp:
            layers += [nn.Conv2d(last, width, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            last = width
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, idx)
        group_idx = ball_query(self.radius, self.nsample, xyz, new_xyz)
        grouped = index_points(xyz, group_idx)
        grouped = grouped - new_xyz.unsqueeze(2)
        if feats is not None:
            grouped = torch.cat([grouped, index_points(feats, group_idx)], dim=-1)
        x = grouped.permute(0, 3, 2, 1)
        x = self.mlp(x)
        return new_xyz, x.max(dim=2).values.permute(0, 2, 1)


class FeaturePropagation(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, mlp: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = in_ch + skip_ch
        for width in mlp:
            layers += [nn.Conv1d(last, width, 1), nn.BatchNorm1d(width), nn.ReLU(inplace=True)]
            last = width
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        feat1: torch.Tensor | None,
        feat2: torch.Tensor,
    ) -> torch.Tensor:
        if feat1 is None:
            return self.mlp(feat2.permute(0, 2, 1)).permute(0, 2, 1)
        dist = torch.cdist(xyz1, xyz2)
        k = min(3, xyz2.shape[1])
        d, idx = torch.topk(dist, k, dim=-1, largest=False)
        w = 1.0 / (d + 1e-8)
        w = w / w.sum(dim=-1, keepdim=True)
        interp = (index_points(feat2, idx) * w.unsqueeze(-1)).sum(dim=2)
        x = torch.cat([interp, feat1], dim=-1).permute(0, 2, 1)
        return self.mlp(x).permute(0, 2, 1)


class PointNet2Seg(nn.Module):
    """PointNet++ segmentation with 3 set-abstraction and 3 propagation layers."""

    def __init__(
        self,
        in_features: int = 4,
        num_classes: int = NUM_CLASSES,
        sa_points: tuple[int, int, int] = (1024, 256, 64),
        sa_radii: tuple[float, float, float] = (0.25, 0.5, 1.0),
        sa_samples: tuple[int, int, int] = (16, 32, 64),
        widths: tuple[int, int, int, int] = (32, 64, 96, 128),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.sa1 = SetAbstraction(sa_points[0], sa_radii[0], sa_samples[0], in_features - 3, (c1, c1))
        self.sa2 = SetAbstraction(sa_points[1], sa_radii[1], sa_samples[1], c1, (c2, c2))
        self.sa3 = SetAbstraction(sa_points[2], sa_radii[2], sa_samples[2], c2, (c3, c4))
        self.fp3 = FeaturePropagation(c4, c2, (c3, c3))
        self.fp2 = FeaturePropagation(c3, c1, (c2, c2))
        self.fp1 = FeaturePropagation(c2, in_features, (c1, c1))
        self.head = nn.Sequential(
            nn.Conv1d(c1, c1, 1),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        xyz = feats[..., :3]
        extra = feats[..., 3:]
        l0_xyz, l0_feat = xyz, extra
        l1_xyz, l1_feat = self.sa1(l0_xyz, l0_feat)
        l2_xyz, l2_feat = self.sa2(l1_xyz, l1_feat)
        l3_xyz, l3_feat = self.sa3(l2_xyz, l2_feat)
        u2 = self.fp3(l2_xyz, l3_xyz, l2_feat, l3_feat)
        u1 = self.fp2(l1_xyz, l2_xyz, l1_feat, u2)
        u0 = self.fp1(l0_xyz, l1_xyz, torch.cat([l0_xyz, l0_feat], dim=-1), u1)
        return self.head(u0.permute(0, 2, 1)).permute(0, 2, 1)


__all__ = ["PointNet2Seg", "PointNetSeg", "ball_query", "farthest_point_sample", "index_points"]
