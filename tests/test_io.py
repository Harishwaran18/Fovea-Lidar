from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.io import ReplayReader, ReplayWriter, load_cloud, save_cloud
from fovea_lidar.types import PointCloud, Scan


@pytest.fixture()
def cloud():
    rng = np.random.default_rng(0)
    return PointCloud(
        rng.normal(size=(200, 3)).astype(np.float32),
        intensity=rng.random(200).astype(np.float32),
        labels=rng.integers(0, 10, 200).astype(np.uint8),
    )


@pytest.mark.parametrize("suffix", [".npz", ".npy", ".bin", ".ply"])
def test_cloud_roundtrip(tmp_path, cloud, suffix):
    path = tmp_path / f"cloud{suffix}"
    save_cloud(path, cloud)
    loaded = load_cloud(path)
    assert loaded.n == cloud.n
    assert np.allclose(loaded.xyz, cloud.xyz, atol=1e-5)
    if suffix == ".npz":
        assert loaded.labels is not None
        assert np.array_equal(loaded.labels, cloud.labels)


def test_ascii_ply(tmp_path, cloud):
    from fovea_lidar.io.cloud import read_ply, write_ply

    path = tmp_path / "a.ply"
    write_ply(path, cloud, binary=False)
    xyz, intensity, labels = read_ply(path)
    assert xyz.shape == (cloud.n, 3)
    assert np.allclose(xyz, cloud.xyz, atol=1e-4)
    assert labels is not None


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError):
        load_cloud(tmp_path / "x.xyz")


def test_replay_roundtrip(tmp_path, cloud):
    writer = ReplayWriter()
    for i in range(3):
        writer.append(Scan(cloud, timestamp=i * 0.1, pose=np.eye(4)))
    path = writer.save(tmp_path / "replay.npz")
    reader = ReplayReader(path)
    assert len(reader) == 3
    first = reader.next()
    assert first is not None and first.points.n == cloud.n
    assert first.timestamp == pytest.approx(0.0)
    assert reader.next() is not None
    assert reader.next() is not None
    assert reader.next() is None
    reader.reset()
    assert reader.next() is not None


def test_replay_preserves_labels(tmp_path, cloud):
    writer = ReplayWriter()
    writer.append(Scan(cloud))
    path = writer.save(tmp_path / "r.npz")
    out = ReplayReader(path).next()
    assert out is not None and out.points.labels is not None
    assert np.array_equal(out.points.labels, cloud.labels)
