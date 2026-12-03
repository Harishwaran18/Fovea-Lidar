"""Synthetic LiDAR city used for training, evaluation and the live demo.

The world is rasterised into a 2.5D height field (top surface height + semantic
label + intensity + dynamic flag) at 15 cm resolution. A spinning LiDAR is
simulated by marching rays through that field: the first cell where the ray
drops below the surface is the return, which reproduces facades, curbs, poles
and moving objects closely enough to train and benchmark the full pipeline
without needing a GPU, a CARLA server or an external dataset.

Limitations are the usual ones of a 2.5D representation: no overhangs or
multi-return (glass/foliage penetration) and a 15 cm lateral quantisation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import pose_from_xy_yaw, yaw_from_pose
from ..labels import Label
from ..types import PointCloud, Scan

LABEL_INTENSITY: dict[int, float] = {
    int(Label.ROAD): 0.12,
    int(Label.SIDEWALK): 0.38,
    int(Label.TERRAIN): 0.22,
    int(Label.BUILDING): 0.52,
    int(Label.WALL): 0.44,
    int(Label.POLE): 0.72,
    int(Label.VEGETATION): 0.28,
    int(Label.VEHICLE): 0.62,
    int(Label.PEDESTRIAN): 0.48,
}


@dataclass(frozen=True)
class CityConfig:
    """Geometry and sensor settings of the synthetic world."""

    size: float = 240.0
    cell: float = 0.15
    seed: int = 7
    block: float = 52.0
    road_width: float = 13.0
    sidewalk_width: float = 2.8
    sidewalk_height: float = 0.12
    terrain_height: float = 0.06
    n_blocks_x: int = 5
    n_parked: int = 26
    n_moving_vehicles: int = 10
    n_pedestrians: int = 16
    n_poles_per_side: int = 12
    n_trees: int = 40
    beams: int = 32
    azimuth_bins: int = 1024
    elevation_min_deg: float = -25.0
    elevation_max_deg: float = 12.0
    sensor_height: float = 1.9
    max_range: float = 100.0
    ray_step: float = 0.15
    coarse_step: float = 1.0
    noise_std: float = 0.02
    dropout: float = 0.02
    ego_speed: float = 7.0
    ego_mode: str = "drive"

    def __post_init__(self) -> None:
        if self.cell <= 0 or self.size <= 0:
            raise ValueError("cell and size must be positive")
        if self.block <= self.road_width + 2 * self.sidewalk_width:
            raise ValueError("block must be larger than road + sidewalks")
        if self.beams < 1 or self.azimuth_bins < 8:
            raise ValueError("invalid sensor pattern")
        if self.ray_step <= 0:
            raise ValueError("ray_step must be positive")


@dataclass
class DynamicObject:
    kind: str
    x: float
    y: float
    z0: float
    height: float
    sx: float
    sy: float
    yaw: float
    speed: float
    label: Label
    axis: str = "x"
    direction: float = 1.0
    extent: float = 120.0
    phase: float = 0.0
    is_dynamic: bool = False

    def advance(self, dt: float) -> None:
        step = self.speed * self.direction * dt
        if self.axis == "x":
            self.x += step
            if abs(self.x) > self.extent:
                self.x = -np.sign(self.x) * self.extent
        else:
            self.y += step
            if abs(self.y) > self.extent:
                self.y = -np.sign(self.y) * self.extent


class SyntheticWorld:
    """Deterministic 2.5D city + ray-cast LiDAR."""

    def __init__(self, config: CityConfig | None = None) -> None:
        self.cfg = config or CityConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.n = int(round(self.cfg.size / self.cfg.cell))
        self.x0 = -self.cfg.size / 2.0
        self._shape = (self.n, self.n)
        self.base_height = np.zeros(self._shape, dtype=np.float32)
        self.base_label = np.zeros(self._shape, dtype=np.uint8)
        self.base_intensity = np.zeros(self._shape, dtype=np.float32)
        self.height = np.zeros(self._shape, dtype=np.float32)
        self.label = np.zeros(self._shape, dtype=np.uint8)
        self.intensity = np.zeros(self._shape, dtype=np.float32)
        self.dynamic_mask = np.zeros(self._shape, dtype=bool)

        self._build_ground()
        self.static_boxes = self._build_static_objects()
        self.moving: list[DynamicObject] = self._build_dynamic_objects()
        self.time = 0.0
        self.ego_x = -self.cfg.size * 0.30
        self.ego_y = 0.0
        self.ego_yaw = 0.0
        self.ego_direction = 1.0
        self.ego_pose = pose_from_xy_yaw(self.ego_x, self.ego_y, 0.0, self.cfg.sensor_height)

        el = np.radians(
            np.linspace(self.cfg.elevation_min_deg, self.cfg.elevation_max_deg, self.cfg.beams)
        )
        az = np.linspace(0.0, 2.0 * np.pi, self.cfg.azimuth_bins, endpoint=False)
        self.elevations = el.astype(np.float32)
        self.azimuths = az.astype(np.float32)
        self._dirs = self._build_directions()
        self._stamp_static()
        self._stamp_dynamic()

    # ------------------------------------------------------------- rasterising
    def _grid_xy(self) -> tuple[np.ndarray, np.ndarray]:
        coords = self.x0 + (np.arange(self.n) + 0.5) * self.cfg.cell
        xx, yy = np.meshgrid(coords, coords)
        return xx, yy

    def _build_ground(self) -> None:
        xx, yy = self._grid_xy()
        cfg = self.cfg
        half_road = cfg.road_width / 2.0
        pitch = cfg.block
        dx = np.abs(((xx + pitch / 2.0) % pitch) - pitch / 2.0)
        dy = np.abs(((yy + pitch / 2.0) % pitch) - pitch / 2.0)
        dist = np.minimum(dx, dy)

        road = dist <= half_road
        walk = (~road) & (dist <= half_road + cfg.sidewalk_width)
        h = np.full(self._shape, cfg.terrain_height, dtype=np.float32)
        h[road] = 0.0
        h[walk] = cfg.sidewalk_height
        lab = np.full(self._shape, int(Label.TERRAIN), dtype=np.uint8)
        lab[road] = int(Label.ROAD)
        lab[walk] = int(Label.SIDEWALK)
        inten = np.zeros(self._shape, dtype=np.float32)
        for lid, value in LABEL_INTENSITY.items():
            inten[lab == lid] = value
        self.base_height = h
        self.base_label = lab
        self.base_intensity = inten

    def _stamp(
        self,
        height: np.ndarray,
        label: np.ndarray,
        intensity: np.ndarray,
        dyn: np.ndarray,
        obj: DynamicObject,
    ) -> None:
        cfg = self.cfg
        cell = cfg.cell
        radius = 0.5 * float(np.hypot(obj.sx, obj.sy)) if obj.kind == "box" else obj.sx / 2.0
        radius = max(radius, 0.6 * cell)
        i0 = int(np.floor((obj.x - radius - self.x0) / cell))
        i1 = int(np.ceil((obj.x + radius - self.x0) / cell))
        j0 = int(np.floor((obj.y - radius - self.x0) / cell))
        j1 = int(np.ceil((obj.y + radius - self.x0) / cell))
        i0, j0 = max(i0, 0), max(j0, 0)
        i1, j1 = min(i1, self.n - 1), min(j1, self.n - 1)
        if i1 < i0 or j1 < j0:
            return
        xs = self.x0 + (np.arange(i0, i1 + 1) + 0.5) * cell
        ys = self.x0 + (np.arange(j0, j1 + 1) + 0.5) * cell
        gx, gy = np.meshgrid(xs, ys)
        dx, dy = gx - obj.x, gy - obj.y
        if obj.kind == "box":
            c, s = np.cos(-obj.yaw), np.sin(-obj.yaw)
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            inside = (np.abs(lx) <= obj.sx / 2.0 + 0.5 * cell) & (np.abs(ly) <= obj.sy / 2.0 + 0.5 * cell)
        else:
            inside = (dx**2 + dy**2) <= (obj.sx / 2.0 + 0.5 * cell) ** 2
        sub_h = height[j0 : j1 + 1, i0 : i1 + 1]
        upd = inside & (obj.height > sub_h)
        if not upd.any():
            return
        sub_h[upd] = obj.height
        label[j0 : j1 + 1, i0 : i1 + 1][upd] = int(obj.label)
        intensity[j0 : j1 + 1, i0 : i1 + 1][upd] = LABEL_INTENSITY.get(int(obj.label), 0.5)
        dyn[j0 : j1 + 1, i0 : i1 + 1][upd] = obj.is_dynamic

    # ------------------------------------------------------------- city content
    def _build_static_objects(self) -> list[DynamicObject]:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 11)
        objects: list[DynamicObject] = []
        half_road = cfg.road_width / 2.0
        inner = half_road + cfg.sidewalk_width
        interior = cfg.block - 2.0 * inner
        n_blocks = int(cfg.size // cfg.block) + 1
        coords = np.arange(-n_blocks, n_blocks + 1) * cfg.block

        for bx in coords:
            for by in coords:
                cx, cy = bx + cfg.block / 2.0, by + cfg.block / 2.0
                if abs(cx) > cfg.size / 2 - 10 or abs(cy) > cfg.size / 2 - 10:
                    continue
                w = interior * rng.uniform(0.45, 0.80)
                d = interior * rng.uniform(0.45, 0.80)
                ox = rng.uniform(-1, 1) * (interior - w) / 2.0
                oy = rng.uniform(-1, 1) * (interior - d) / 2.0
                height = float(rng.uniform(6.0, 26.0))
                objects.append(
                    DynamicObject(
                        kind="box",
                        x=cx + ox,
                        y=cy + oy,
                        z0=0.0,
                        height=height,
                        sx=float(w),
                        sy=float(d),
                        yaw=0.0,
                        speed=0.0,
                        label=Label.BUILDING,
                    )
                )
                if rng.random() < 0.35:
                    wh = float(rng.uniform(1.2, 2.2))
                    objects.append(
                        DynamicObject(
                            kind="box",
                            x=cx + rng.uniform(-1, 1) * interior * 0.4,
                            y=cy - interior * 0.42,
                            z0=0.0,
                            height=wh,
                            sx=float(rng.uniform(4.0, 9.0)),
                            sy=0.25,
                            yaw=0.0,
                            speed=0.0,
                            label=Label.WALL,
                        )
                    )

        # street furniture along every road (both sides)
        step = cfg.block / 4.0
        s = -cfg.size / 2 + 6.0
        while s < cfg.size / 2 - 6.0:
            for offset in (-(half_road + cfg.sidewalk_width * 0.5), half_road + cfg.sidewalk_width * 0.5):
                objects.append(
                    DynamicObject(
                        kind="cylinder",
                        x=s,
                        y=offset,
                        z0=cfg.sidewalk_height,
                        height=float(rng.uniform(5.0, 7.0)),
                        sx=0.30,
                        sy=0.30,
                        yaw=0.0,
                        speed=0.0,
                        label=Label.POLE,
                    )
                )
                objects.append(
                    DynamicObject(
                        kind="cylinder",
                        x=offset,
                        y=s,
                        z0=cfg.sidewalk_height,
                        height=float(rng.uniform(5.0, 7.0)),
                        sx=0.30,
                        sy=0.30,
                        yaw=0.0,
                        speed=0.0,
                        label=Label.POLE,
                    )
                )
            s += step

        # trees in the block interiors
        for _ in range(cfg.n_trees):
            x = float(rng.uniform(-cfg.size / 2 + 12, cfg.size / 2 - 12))
            y = float(rng.uniform(-cfg.size / 2 + 12, cfg.size / 2 - 12))
            objects.append(
                DynamicObject(
                    kind="cylinder",
                    x=x,
                    y=y,
                    z0=cfg.terrain_height,
                    height=float(rng.uniform(4.0, 8.0)),
                    sx=float(rng.uniform(1.4, 2.6)),
                    sy=0.0,
                    yaw=0.0,
                    speed=0.0,
                    label=Label.VEGETATION,
                )
            )

        # parked cars along the kerb
        for _ in range(cfg.n_parked):
            along_x = rng.random() < 0.5
            lane = rng.choice([-1.0, 1.0]) * (half_road - 1.1)
            pos = float(rng.uniform(-cfg.size / 2 + 12, cfg.size / 2 - 12))
            objects.append(
                DynamicObject(
                    kind="box",
                    x=pos if along_x else lane,
                    y=lane if along_x else pos,
                    z0=0.0,
                    height=1.5,
                    sx=4.4,
                    sy=1.85,
                    yaw=0.0 if along_x else np.pi / 2,
                    speed=0.0,
                    label=Label.VEHICLE,
                )
            )
        return objects

    def _build_dynamic_objects(self) -> list[DynamicObject]:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 29)
        half_road = cfg.road_width / 2.0
        extent = cfg.size / 2 - 15
        objects: list[DynamicObject] = []
        for i in range(cfg.n_moving_vehicles):
            axis = "x" if i % 2 == 0 else "y"
            direction = 1.0 if (i // 2) % 2 == 0 else -1.0
            lane = direction * (half_road * 0.45)
            pos = float(rng.uniform(-extent, extent))
            objects.append(
                DynamicObject(
                    kind="box",
                    x=pos if axis == "x" else lane,
                    y=lane if axis == "x" else pos,
                    z0=0.0,
                    height=1.55,
                    sx=4.3,
                    sy=1.8,
                    yaw=0.0 if axis == "x" else np.pi / 2,
                    speed=float(rng.uniform(4.0, 10.0)),
                    label=Label.VEHICLE,
                    axis=axis,
                    direction=direction,
                    extent=extent,
                    is_dynamic=True,
                )
            )
        for i in range(cfg.n_pedestrians):
            axis = "x" if i % 2 == 0 else "y"
            direction = 1.0 if i % 4 < 2 else -1.0
            lane = direction * (half_road + cfg.sidewalk_width * 0.5)
            pos = float(rng.uniform(-extent, extent))
            objects.append(
                DynamicObject(
                    kind="cylinder",
                    x=pos if axis == "x" else lane,
                    y=lane if axis == "x" else pos,
                    z0=cfg.sidewalk_height,
                    height=float(rng.uniform(1.6, 1.9)),
                    sx=0.55,
                    sy=0.55,
                    yaw=0.0,
                    speed=float(rng.uniform(0.8, 1.6)),
                    label=Label.PEDESTRIAN,
                    axis=axis,
                    direction=direction,
                    extent=extent,
                    is_dynamic=True,
                )
            )
        return objects

    # ------------------------------------------------------------- height field
    def _stamp_static(self) -> None:
        h = self.base_height.copy()
        lab = self.base_label.copy()
        inten = self.base_intensity.copy()
        dyn = np.zeros(self._shape, dtype=bool)
        for obj in self.static_boxes:
            self._stamp(h, lab, inten, dyn, obj)
        self.static_height = h
        self.static_label = lab
        self.static_intensity = inten
        self.height = h.copy()
        self.label = lab.copy()
        self.intensity = inten.copy()
        self.dynamic_mask = dyn

    def _stamp_dynamic(self) -> None:
        self.height[:] = self.static_height
        self.label[:] = self.static_label
        self.intensity[:] = self.static_intensity
        self.dynamic_mask[:] = False
        for obj in self.moving:
            self._stamp(self.height, self.label, self.intensity, self.dynamic_mask, obj)
        self._build_coarse()

    def _build_coarse(self) -> None:
        b = max(1, int(round(self.cfg.coarse_step / self.cfg.cell)))
        m = self.n // b
        grid = self.height[: m * b, : m * b].reshape(m, b, m, b).max(axis=(1, 3))
        self._coarse = grid
        self._coarse_b = b
        self._coarse_cell = b * self.cfg.cell

    def _build_directions(self) -> np.ndarray:
        el = self.elevations[:, None]
        az = self.azimuths[None, :]
        dx = np.cos(el) * np.cos(az)
        dy = np.cos(el) * np.sin(az)
        dz = np.broadcast_to(np.sin(el), dx.shape)
        return np.stack([dx.ravel(), dy.ravel(), dz.ravel()], axis=1).astype(np.float32)

    # ------------------------------------------------------------------ sensing
    def _march(
        self,
        ox: float,
        oy: float,
        oz: float,
        dx: np.ndarray,
        dy: np.ndarray,
        dz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Two-phase ray march: 1 m blocks first, then 15 cm cells.

        The coarse grid stores the *maximum* height per block, so a block is only
        skipped when the ray is provably above everything inside it; rays that
        enter a block but miss every fine cell resume the coarse sweep. Thin
        objects (poles) are therefore never tunnelled through, unlike a plain
        fixed-step march, while empty space is crossed in 1 m jumps.
        """
        cfg = self.cfg
        cell = float(cfg.cell)
        fine_step = float(cfg.ray_step)
        n_side = self.n
        x0 = self.x0
        height = self.height
        coarse = self._coarse
        ccell = float(self._coarse_cell)
        nc = coarse.shape[0]
        n_rays = len(dx)
        max_range = float(cfg.max_range)

        hit_t = np.full(n_rays, np.inf, dtype=np.float64)
        hit_idx = np.full(n_rays, -1, dtype=np.int64)
        t = np.full(n_rays, ccell, dtype=np.float64)
        active = np.ones(n_rays, dtype=bool)
        max_fine = int(np.ceil(2.0 * ccell / fine_step)) + 2

        while True:
            cand = np.full(n_rays, -1.0, dtype=np.float64)
            sweeping = active.copy()
            while True:
                idx = np.flatnonzero(sweeping)
                if idx.size == 0:
                    break
                tt = t[idx]
                ix = ((ox + dx[idx] * tt - x0) / ccell).astype(np.int64)
                iy = ((oy + dy[idx] * tt - x0) / ccell).astype(np.int64)
                inside = (ix >= 0) & (ix < nc) & (iy >= 0) & (iy < nc)
                cx = np.clip(ix, 0, nc - 1)
                cy = np.clip(iy, 0, nc - 1)
                pz = oz + dz[idx] * tt
                entered = inside & (pz <= coarse[cy, cx])
                cand[idx[entered]] = tt[entered]
                t[idx] = tt + ccell
                far = t[idx] > max_range
                done = entered | ~inside | far
                sweeping[idx[done]] = False
                active[idx[far | ~inside]] = False

            ci = np.flatnonzero(cand >= 0)
            if ci.size == 0:
                break
            fine_t = np.maximum(cand[ci] - ccell, fine_step)
            fine_active = np.ones(ci.size, dtype=bool)
            for _ in range(max_fine):
                idx = np.flatnonzero(fine_active)
                if idx.size == 0:
                    break
                tt = fine_t[idx]
                rays = ci[idx]
                ix = ((ox + dx[rays] * tt - x0) / cell).astype(np.int64)
                iy = ((oy + dy[rays] * tt - x0) / cell).astype(np.int64)
                inside = (ix >= 0) & (ix < n_side) & (iy >= 0) & (iy < n_side)
                cx = np.clip(ix, 0, n_side - 1)
                cy = np.clip(iy, 0, n_side - 1)
                pz = oz + dz[rays] * tt
                hit = inside & (pz <= height[cy, cx])
                if hit.any():
                    hx = rays[hit]
                    hit_t[hx] = tt[hit]
                    hit_idx[hx] = cy[hit] * n_side + cx[hit]
                    fine_active[idx[hit]] = False
                    active[hx] = False
                fine_t[idx] = tt + fine_step
                over = fine_t[idx] > cand[rays] + 2.0 * cell
                if over.any():
                    fine_active[idx[over]] = False
            unresolved = ci[fine_active]
            if unresolved.size:
                t[unresolved] = cand[unresolved] + 2.0 * cell
            if not active.any():
                break
        return hit_t, hit_idx

    def render(self, pose: np.ndarray | None = None, rng: np.random.Generator | None = None) -> PointCloud:
        """Ray-cast one sweep from ``pose`` (sensor-to-world, metres)."""
        pose = self.ego_pose if pose is None else np.asarray(pose, dtype=np.float64)
        rng = rng or self.rng
        cfg = self.cfg
        ox, oy, oz = float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])
        yaw = yaw_from_pose(pose)
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        d = self._dirs
        dx = c * d[:, 0] - s * d[:, 1]
        dy = s * d[:, 0] + c * d[:, 1]
        dz = d[:, 2]

        hit_t, hit_idx = self._march(ox, oy, oz, dx, dy, dz)
        valid = hit_idx >= 0
        if not valid.any():
            return PointCloud(np.zeros((0, 3), np.float32))
        hi = hit_idx[valid]
        r = hit_t[valid] + rng.normal(0.0, cfg.noise_std, size=valid.sum())
        # Points are reported in the *sensor* frame (the Scan carries the pose),
        # so use the unrotated ray directions here.
        xyz = np.stack([d[valid, 0] * r, d[valid, 1] * r, d[valid, 2] * r], axis=1).astype(np.float32)
        inten = self.intensity.ravel()[hi] + rng.normal(0.0, 0.02, size=len(hi)).astype(np.float32)
        lab = self.label.ravel()[hi]
        dyn = self.dynamic_mask.ravel()[hi]
        keep = rng.random(len(hi)) >= cfg.dropout
        return PointCloud(
            xyz[keep],
            intensity=np.clip(inten[keep], 0.0, 1.0),
            labels=lab[keep],
            dynamic=dyn[keep],
        )

    # ------------------------------------------------------------------- motion
    def step(self, dt: float | None = None, rng: np.random.Generator | None = None) -> Scan:
        cfg = self.cfg
        dt = 0.1 if dt is None else float(dt)
        self.time += dt
        if cfg.ego_mode == "drive":
            limit = cfg.size / 2 - 25
            self.ego_x += cfg.ego_speed * self.ego_direction * dt
            if self.ego_x > limit:
                self.ego_x, self.ego_direction = limit, -1.0
            elif self.ego_x < -limit:
                self.ego_x, self.ego_direction = -limit, 1.0
            self.ego_y = cfg.road_width * 0.25 + 0.35 * np.sin(self.time * 0.35)
            self.ego_yaw = 0.0 if self.ego_direction > 0 else np.pi
            self.ego_pose = pose_from_xy_yaw(self.ego_x, self.ego_y, self.ego_yaw, cfg.sensor_height)
        for obj in self.moving:
            obj.advance(dt)
        self._stamp_dynamic()
        cloud = self.render(self.ego_pose, rng)
        return Scan(points=cloud, timestamp=self.time, pose=self.ego_pose.copy(), source="synthetic")

    def sample_pose(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Random pose on the road network (training / evaluation)."""
        rng = rng or self.rng
        cfg = self.cfg
        limit = cfg.size / 2 - 20
        lane = cfg.road_width * 0.25
        axis = int(rng.integers(0, 2))
        direction = float(rng.choice([-1.0, 1.0]))
        pos = float(rng.uniform(-limit, limit))
        lateral = direction * lane + float(rng.uniform(-0.4, 0.4))
        yaw = 0.0 if direction > 0 else np.pi
        if axis == 1:
            return pose_from_xy_yaw(lateral, pos, yaw + np.pi / 2, cfg.sensor_height)
        return pose_from_xy_yaw(pos, lateral, yaw, cfg.sensor_height)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.cfg = CityConfig(**{**self.cfg.__dict__, "seed": int(seed)})
        self.__init__(self.cfg)  # type: ignore[misc]

    def ground_truth(self) -> dict[str, np.ndarray | float]:
        """The simulator's own 2.5D map, for evaluating the reconstructed one."""
        return {
            "height": self.height,
            "label": self.label,
            "intensity": self.intensity,
            "dynamic": self.dynamic_mask,
            "cell": self.cfg.cell,
            "origin": self.x0,
            "ego_pose": self.ego_pose.copy(),
        }

    def object_count(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for obj in list(self.static_boxes) + list(self.moving):
            key = Label(obj.label).name.lower()
            counts[key] = counts.get(key, 0) + 1
        return counts


__all__ = ["CityConfig", "DynamicObject", "SyntheticWorld"]
