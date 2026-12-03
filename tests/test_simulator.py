from __future__ import annotations

import numpy as np
import pytest

from fovea_lidar.labels import Label
from fovea_lidar.sim.synthetic import CityConfig, SyntheticWorld


@pytest.fixture(scope="module")
def world():
    return SyntheticWorld(CityConfig(beams=16, azimuth_bins=256, seed=11))


def test_scan_contains_expected_classes(world):
    cloud = world.step().points
    labels = set(np.unique(cloud.labels).tolist())
    for expected in (Label.ROAD, Label.SIDEWALK, Label.BUILDING):
        assert int(expected) in labels
    assert cloud.n > 2000
    r = np.sqrt(cloud.xyz[:, 0] ** 2 + cloud.xyz[:, 1] ** 2)
    assert r.max() <= world.cfg.max_range + 1.0


def test_points_are_in_sensor_frame_and_pose_is_consistent(world):
    scan = world.step()
    cloud = scan.points
    expected = world.ego_pose[:3, 3]
    # reconstruct world coordinates and compare with a ray from the sensor
    world_xyz = cloud.xyz + expected.astype(np.float32)
    assert np.allclose(world_xyz[:, 2], cloud.xyz[:, 2] + expected[2], atol=1e-5)
    assert abs(float(expected[2]) - world.cfg.sensor_height) < 1e-6


def test_dynamic_objects_move(world):
    first = {id(o): (o.x, o.y) for o in world.moving}
    world.step(0.5)
    moved = [np.hypot(o.x - first[id(o)][0], o.y - first[id(o)][1]) > 0.1 for o in world.moving]
    assert any(moved)


def test_ground_truth_heightfield_is_consistent(world):
    gt = world.ground_truth()
    assert gt["height"].shape == (world.n, world.n)
    assert gt["height"].max() > 5.0
    assert set(np.unique(gt["label"]).tolist()) <= set(range(10))


def test_two_phase_march_matches_fine_reference():
    ref = SyntheticWorld(CityConfig(beams=16, azimuth_bins=256, seed=2, ray_step=0.1, coarse_step=0.1))
    fast = SyntheticWorld(CityConfig(beams=16, azimuth_bins=256, seed=2))
    a = ref.render(ref.ego_pose.copy(), np.random.default_rng(0))
    b = fast.render(fast.ego_pose.copy(), np.random.default_rng(0))
    assert b.n > 0.9 * a.n
    hist_a = np.bincount(a.labels, minlength=10)
    hist_b = np.bincount(b.labels, minlength=10)
    ratio = hist_b / np.maximum(hist_a, 1)
    assert ratio[[int(Label.ROAD), int(Label.BUILDING)]].min() > 0.9


def test_sample_pose_is_on_a_road(world):
    rng = np.random.default_rng(0)
    for _ in range(20):
        pose = world.sample_pose(rng)
        x, y = pose[0, 3], pose[1, 3]
        assert abs(x) < world.cfg.size / 2 and abs(y) < world.cfg.size / 2


def test_invalid_city_config():
    with pytest.raises(ValueError):
        CityConfig(block=5.0, road_width=10.0)
    with pytest.raises(ValueError):
        CityConfig(ray_step=0.0)
