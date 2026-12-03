"""Sub-manifold sparse 3D convolution for LiDAR segmentation.

A dependency-free (no ``torch-scatter``/``MinkowskiEngine``) implementation:
voxel coordinates are hashed into int64 keys, neighbours are found with
``searchsorted`` on the sorted key array, and the convolution is a sum of
gathered, weight-multiplied feature blocks. Memory and compute scale with the
number of *occupied* voxels only, which is the whole point of sparse convs.
"""

from __future__ import annotations

import torch
from torch import nn

from ..labels import NUM_CLASSES


def voxelize(xyz: torch.Tensor, size: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(coords (M, 3) int64 sorted, inverse (N,))`` for ``xyz (N, 3)``."""
    ijk = torch.floor(xyz / float(size)).to(torch.int64)
    coords, inverse = torch.unique(ijk, dim=0, return_inverse=True)
    return coords, inverse


def build_neighbors(coords: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """``(K, M)`` neighbour row indices (``-1`` when empty) for a k^3 kernel."""
    if kernel % 2 == 0:
        raise ValueError("kernel must be odd")
    half = kernel // 2
    lo = coords.min(dim=0).values
    hi = coords.max(dim=0).values
    base = int((hi - lo).max().item()) + 2 * half + 2
    local = coords - lo + half
    keys = (local[:, 0] * base + local[:, 1]) * base + local[:, 2]
    offsets = []
    for dz in range(-half, half + 1):
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                offsets.append((dx * base + dy) * base + dz)
    offsets_t = torch.tensor(offsets, dtype=keys.dtype, device=keys.device)
    neighbor_keys = keys.unsqueeze(0) + offsets_t.unsqueeze(1)  # (K, M)
    pos = torch.searchsorted(keys, neighbor_keys.contiguous())
    pos = pos.clamp(max=len(keys) - 1)
    found = keys[pos] == neighbor_keys
    return torch.where(found, pos, torch.full_like(pos, -1))


class SubMConv3d(nn.Module):
    """Sub-manifold sparse convolution: output only where input exists."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3) -> None:
        super().__init__()
        self.kernel = kernel
        k = kernel**3
        self.weight = nn.Parameter(torch.empty(k, in_ch, out_ch))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, feats: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        out = self.bias.unsqueeze(0).expand(feats.shape[0], -1).clone()
        for k in range(neighbors.shape[0]):
            nb = neighbors[k]
            valid = nb >= 0
            gathered = feats[nb.clamp_min(0)]
            out = out + (gathered @ self.weight[k]) * valid.unsqueeze(1)
        return out


class SparseConvSeg(nn.Module):
    """Voxel feature encoder + residual sub-manifold convs + per-point head."""

    def __init__(
        self,
        in_features: int = 4,
        num_classes: int = NUM_CLASSES,
        voxel_size: float = 0.15,
        widths: tuple[int, ...] = (16, 32, 32),
        kernel: int = 3,
    ) -> None:
        super().__init__()
        self.voxel_size = voxel_size
        self.kernel = kernel
        self.stem = nn.Linear(in_features + 3, widths[0])
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i, width in enumerate(widths):
            cin = widths[i - 1] if i else widths[0]
            self.convs.append(SubMConv3d(cin, width, kernel))
            self.norms.append(nn.LayerNorm(width))
        self.head = nn.Sequential(
            nn.Linear(widths[-1], widths[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(widths[-1], num_classes),
        )

    def _forward_single(self, feats: torch.Tensor) -> torch.Tensor:
        coords, inverse = voxelize(feats[:, :3], self.voxel_size)
        m = coords.shape[0]
        counts = torch.bincount(inverse, minlength=m).clamp_min(1).to(feats.dtype)
        summed = torch.zeros(m, feats.shape[1], dtype=feats.dtype, device=feats.device)
        summed.index_add_(0, inverse, feats)
        vfeat = summed / counts.unsqueeze(1)
        centre = (coords.to(feats.dtype) + 0.5) * self.voxel_size / 50.0
        x = self.stem(torch.cat([vfeat, centre], dim=1))
        neighbors = build_neighbors(coords, self.kernel)
        for conv, norm in zip(self.convs, self.norms, strict=True):
            residual = x
            x = torch.relu(norm(conv(x, neighbors)))
            x = x + residual if residual.shape == x.shape else x
        return self.head(x)[inverse]

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.stack([self._forward_single(f) for f in feats], dim=0)


__all__ = ["SparseConvSeg", "SubMConv3d", "build_neighbors", "voxelize"]
