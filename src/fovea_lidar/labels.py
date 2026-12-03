"""Semantic taxonomy shared by the simulator, the models and the map."""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class Label(IntEnum):
    """Per-point semantic classes used across the whole pipeline."""

    UNKNOWN = 0
    ROAD = 1
    SIDEWALK = 2
    TERRAIN = 3
    BUILDING = 4
    WALL = 5
    POLE = 6
    VEGETATION = 7
    VEHICLE = 8
    PEDESTRIAN = 9


NUM_CLASSES = len(Label)
IGNORE_INDEX = 255

NAMES: tuple[str, ...] = (
    "unknown",
    "road",
    "sidewalk",
    "terrain",
    "building",
    "wall",
    "pole",
    "vegetation",
    "vehicle",
    "pedestrian",
)

# Distinct, colour-blind-friendly palette (RGB).
PALETTE: np.ndarray = np.array(
    [
        [70, 70, 74],  # unknown
        [92, 99, 112],  # road
        [178, 180, 172],  # sidewalk
        [104, 136, 74],  # terrain
        [196, 116, 58],  # building
        [146, 84, 52],  # wall
        [232, 196, 62],  # pole
        [58, 152, 86],  # vegetation
        [64, 118, 232],  # vehicle
        [232, 72, 96],  # pedestrian
    ],
    dtype=np.uint8,
)

DRIVABLE: tuple[Label, ...] = (Label.ROAD,)
WALKABLE: tuple[Label, ...] = (Label.SIDEWALK, Label.TERRAIN)
STATIC_OBSTACLE: tuple[Label, ...] = (Label.BUILDING, Label.WALL, Label.POLE, Label.VEGETATION)
DYNAMIC: tuple[Label, ...] = (Label.VEHICLE, Label.PEDESTRIAN)
OBSTACLE: tuple[Label, ...] = STATIC_OBSTACLE + DYNAMIC

# Default class weights for the training loss: rare, safety-critical classes
# (poles, pedestrians) get a higher weight than the dominant ground classes.
CLASS_WEIGHTS: tuple[float, ...] = (0.2, 1.0, 1.5, 1.0, 1.5, 2.0, 2.5, 1.5, 2.0, 3.0)


def _mask_for(labels: np.ndarray, members: tuple[Label, ...]) -> np.ndarray:
    mask = np.zeros(labels.shape, dtype=bool)
    for member in members:
        mask |= labels == int(member)
    return mask


def is_drivable(labels: np.ndarray) -> np.ndarray:
    """Boolean mask of drivable cells/points (road surface only)."""
    return _mask_for(labels, DRIVABLE)


def is_walkable(labels: np.ndarray) -> np.ndarray:
    return _mask_for(labels, WALKABLE)


def is_dynamic(labels: np.ndarray) -> np.ndarray:
    return _mask_for(labels, DYNAMIC)


def is_obstacle(labels: np.ndarray) -> np.ndarray:
    return _mask_for(labels, OBSTACLE)


def palette_rgb(labels: np.ndarray) -> np.ndarray:
    """Map an array of label ids to an ``(N, 3)`` uint8 RGB array."""
    labels = np.asarray(labels)
    clipped = np.clip(labels, 0, NUM_CLASSES - 1).astype(np.intp)
    return PALETTE[clipped]


def names_of(labels: np.ndarray) -> list[str]:
    return [NAMES[int(v)] if 0 <= int(v) < NUM_CLASSES else "unknown" for v in np.ravel(labels)]


# CARLA semantic LiDAR tags (carla.LidarDetection.object_tag) -> our taxonomy.
CARLA_TAG_TO_LABEL: dict[int, Label] = {
    0: Label.UNKNOWN,  # Unlabeled
    1: Label.ROAD,  # Road
    2: Label.ROAD,  # RoadLine
    3: Label.SIDEWALK,  # SideWalk
    4: Label.TERRAIN,  # Terrain
    5: Label.BUILDING,  # Building
    6: Label.WALL,  # Wall
    7: Label.WALL,  # Fence
    8: Label.VEGETATION,  # Vegetation
    9: Label.POLE,  # Pole
    10: Label.VEHICLE,  # Car
    11: Label.PEDESTRIAN,  # Pedestrian
    12: Label.POLE,  # TrafficSign
    13: Label.POLE,  # TrafficLight
    14: Label.VEHICLE,  # Rider
    15: Label.VEHICLE,  # Truck
    16: Label.VEHICLE,  # Bus
    17: Label.VEHICLE,  # Train
    18: Label.VEHICLE,  # Motorcycle
    19: Label.VEHICLE,  # Bicycle
    20: Label.UNKNOWN,  # Static
    21: Label.UNKNOWN,  # Dynamic
    22: Label.UNKNOWN,  # Other
}
