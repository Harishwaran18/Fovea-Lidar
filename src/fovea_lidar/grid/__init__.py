"""Foveated (variable-resolution) 2.5D grid engine."""

from .elevation import ElevationMap, MapSnapshot
from .foveation import CellAssignment, FoveationLevel, FoveationLevels

__all__ = ["CellAssignment", "ElevationMap", "FoveationLevel", "FoveationLevels", "MapSnapshot"]
