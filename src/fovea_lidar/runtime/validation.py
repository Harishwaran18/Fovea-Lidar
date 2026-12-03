"""Scan validation, timestamp gating and a sensor watchdog.

A live system sees truncated UDP sweeps, NaNs from a failing driver, duplicate
frames and stale queues. None of these may corrupt the map, so every scan is
checked before fusion and rejected scans are counted instead of raised into the
mapping loop.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import PipelineConfig, SourceConfig
from ..types import Scan


class InvalidScanError(ValueError):
    """A scan that must not be fused into the map."""


def validate_scan(
    scan: Scan,
    pipeline: PipelineConfig | None = None,
    source: SourceConfig | None = None,
    last_timestamp: float | None = None,
    now: float | None = None,
) -> str | None:
    """Return a human-readable rejection reason, or ``None`` when valid."""
    cfg = pipeline or PipelineConfig()
    src = source or SourceConfig()
    points = scan.points
    if len(points) < cfg.min_points:
        return f"too few points ({len(points)} < {cfg.min_points})"
    xyz = points.xyz
    if not np.isfinite(xyz).all():
        return "non-finite coordinates"
    if not np.isfinite(scan.pose).all():
        return "non-finite pose"

    stamp = float(scan.timestamp)
    if not math.isfinite(stamp):
        return "non-finite timestamp"
    # 0.0 means "this source has no clock"; it must not be treated as stale.
    if stamp > 0.0 and last_timestamp is not None and last_timestamp > 0.0 and stamp <= last_timestamp:
        return f"duplicate or out-of-order timestamp ({stamp:.6f} <= {last_timestamp:.6f})"
    if stamp > 1e8:
        wall = time.time() if now is None else now
        if wall - stamp > src.max_scan_age_s:
            return f"stale scan ({(wall - stamp) * 1000:.0f} ms old)"
    return None


@dataclass
class SensorWatchdog:
    """Tracks whether the sensor is still delivering scans."""

    timeout_s: float = 2.0
    _last_seen: float = field(default_factory=time.monotonic)
    _seen: int = 0

    def mark(self) -> None:
        self._last_seen = time.monotonic()
        self._seen += 1

    def age_s(self) -> float:
        return time.monotonic() - self._last_seen

    def stale(self) -> bool:
        return self.age_s() > self.timeout_s

    def status(self) -> dict[str, Any]:
        return {
            "stale": self.stale(),
            "age_s": round(self.age_s(), 3),
            "scans": self._seen,
            "timeout_s": self.timeout_s,
        }


__all__ = ["InvalidScanError", "SensorWatchdog", "validate_scan"]
