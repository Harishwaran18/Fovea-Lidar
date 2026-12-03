# ruff: noqa: E402 - the torch import guard must run before the model imports
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fovea_lidar.config import (
    ModelConfig,  # noqa: E402
    SourceConfig,  # noqa: E402
)
from fovea_lidar.labels import NUM_CLASSES  # noqa: E402
from fovea_lidar.model.classical import segment_classical  # noqa: E402
from fovea_lidar.model.factory import build_model, load_checkpoint, save_checkpoint  # noqa: E402
from fovea_lidar.model.pointnet import (  # noqa: E402
    PointNet2Seg,
    PointNetSeg,
    ball_query,
    farthest_point_sample,
)
from fovea_lidar.model.segmenter import TorchSegmenter  # noqa: E402
from fovea_lidar.model.sparseconv import SparseConvSeg, build_neighbors, voxelize  # noqa: E402
from fovea_lidar.sim.sources import SyntheticSource  # noqa: E402


@pytest.mark.parametrize("arch", ["pointnet", "pointnet2", "sparseconv"])
def test_forward_shapes(arch):
    model = build_model(ModelConfig(arch=arch, hidden=16, voxel_size=0.3))
    feats = torch.randn(2, 256, 4)
    out = model(feats)
    assert out.shape == (2, 256, NUM_CLASSES)
    assert torch.isfinite(out).all()


def test_fps_and_ball_query():
    xyz = torch.rand(1, 512, 3)
    idx = farthest_point_sample(xyz, 64)
    assert idx.shape == (1, 64)
    assert len(torch.unique(idx)) == 64
    grouped = ball_query(0.5, 16, xyz, xyz[:, :8])
    assert grouped.shape == (1, 8, 16)


def test_sparse_conv_neighbours():
    coords = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=torch.int64)
    nb = build_neighbors(coords, kernel=3)
    assert nb.shape == (27, 3)
    # each voxel must see itself in the centre slot (index 13 for a 3^3 kernel)
    assert torch.equal(nb[13], torch.arange(3))
    keys, inverse = voxelize(torch.rand(100, 3) * 3, 1.0)
    assert inverse.max() < len(keys)


def test_loss_decreases_on_a_fixed_batch():
    from fovea_lidar.model.losses import SegmentationLoss

    torch.manual_seed(0)
    model = PointNetSeg(hidden=16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = SegmentationLoss(NUM_CLASSES)
    rng = np.random.default_rng(0)
    feats = torch.from_numpy(rng.normal(size=(2, 512, 4)).astype(np.float32))
    labels = torch.from_numpy(rng.integers(0, 4, size=(2, 512)))
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = crit(model(feats), labels)
        loss.backward()
        opt.step()
        losses.append(loss.detach().item())
    assert losses[-1] < losses[0] * 0.7


def test_checkpoint_roundtrip(tmp_path):
    cfg = ModelConfig(arch="pointnet", hidden=16)
    model = build_model(cfg)
    path = save_checkpoint(tmp_path / "m.pt", model, cfg, metrics={"miou": 0.5})
    loaded, loaded_cfg, metrics = load_checkpoint(path)
    assert loaded_cfg.arch == "pointnet"
    assert metrics["miou"] == 0.5
    model.eval()
    x = torch.randn(1, 64, 4)
    with torch.inference_mode():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_torch_segmenter_subsamples_and_propagates():
    model = PointNetSeg(hidden=8)
    seg = TorchSegmenter(model, max_points=256, num_classes=NUM_CLASSES)
    source = SyntheticSource(SourceConfig(beams=16, azimuth_bins=64))
    cloud = source.next().points
    assert cloud.n > 256
    labels = seg.predict(cloud)
    assert labels.shape == (cloud.n,)
    assert labels.dtype == np.uint8
    probs = seg.predict_proba(cloud)
    assert probs.shape == (cloud.n, NUM_CLASSES)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_classical_segmenter_runs():
    source = SyntheticSource(SourceConfig(beams=16, azimuth_bins=64))
    cloud = source.next().points
    labels = segment_classical(cloud)
    assert labels.shape == (cloud.n,)
    assert set(np.unique(labels).tolist()) <= set(range(NUM_CLASSES))
    assert (labels == 1).sum() > 0


def test_sparse_conv_gradient_flows():
    model = SparseConvSeg(voxel_size=0.5, widths=(8, 8))
    out = model(torch.randn(1, 128, 4))
    out.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_pointnet2_backward():
    model = PointNet2Seg(sa_points=(64, 16, 8), widths=(8, 8, 8, 8))
    out = model(torch.randn(1, 128, 4))
    out.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
