"""Top-down rasteriser for the 2.5D map (numpy only, no plotting stack).

Cells are painted coarse-to-fine so the fine foveal cells always win, then a
hill-shade derived from the elevation buffer modulates the colours. Because the
foveated cells tile the plane exactly, the result has no gaps and no seams at
the ring boundaries.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry import fill_nan_pyramid
from ..labels import NUM_CLASSES, PALETTE, Label

MODES = ("semantic", "resolution", "elevation", "traversability", "density", "confidence", "dynamic")

_KNOTS = {
    "turbo": [
        (0.00, (48, 18, 59)),
        (0.15, (70, 107, 227)),
        (0.35, (24, 189, 208)),
        (0.52, (120, 214, 110)),
        (0.68, (226, 196, 68)),
        (0.85, (214, 96, 49)),
        (1.00, (122, 4, 3)),
    ],
    "viridis": [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ],
}


@dataclass(frozen=True)
class RenderStyle:
    width: int = 900
    height: int = 900
    extent: float = 100.0
    mode: str = "semantic"
    show_rings: bool = True
    show_ego: bool = True
    show_scale_bar: bool = True
    show_ground_layer: bool = True
    hillshade: bool = True
    background: tuple[int, int, int] = (13, 15, 21)
    min_height: float = -0.4
    max_height: float = 12.0
    ego_xy: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.width < 32 or self.height < 32:
            raise ValueError("render size is too small")


def colormap(values: np.ndarray, name: str = "turbo") -> np.ndarray:
    knots = _KNOTS[name]
    xs = np.array([k[0] for k in knots])
    rgb = np.array([k[1] for k in knots], dtype=np.float64) / 255.0
    t = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    out = np.stack([np.interp(t, xs, rgb[:, i]) for i in range(3)], axis=-1)
    return out


def _splat(buf: np.ndarray, px: np.ndarray, py: np.ndarray, values: np.ndarray, radius: int) -> None:
    """Write ``values`` into a 2D or 3D buffer, optionally dilated by ``radius``."""
    if len(px) == 0:
        return
    h, w = buf.shape[:2]
    r = int(max(0, min(radius, 24)))
    offs = np.arange(-r, r + 1)
    oy, ox = np.meshgrid(offs, offs, indexing="ij")
    xs = px[:, None] + ox.ravel()[None, :]
    ys = py[:, None] + oy.ravel()[None, :]
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if buf.ndim == 2:
        vals = np.broadcast_to(values[:, None], xs.shape)
    else:
        vals = np.broadcast_to(values[:, None, :], xs.shape + (values.shape[-1],))
    buf[ys[inside], xs[inside]] = vals[inside]


def _cell_colors(
    snap: Any, style: RenderStyle, shade: np.ndarray | None, page: np.ndarray
) -> dict[str, np.ndarray]:
    dominant = np.asarray(snap["dominant"], dtype=np.intp)
    height = np.asarray(snap["height"], dtype=np.float64)
    n_points = np.asarray(snap["n_points"], dtype=np.float64)
    conf = np.asarray(snap["confidence"], dtype=np.float64)
    dyn = np.asarray(snap["dynamic"], dtype=np.float64)
    trav = np.asarray(snap["traversable"], dtype=bool)
    palette = PALETTE[np.clip(dominant, 0, NUM_CLASSES - 1)].astype(np.float64) / 255.0
    if shade is None:
        shade = np.full(len(height), 0.85)

    lifted = np.clip(height, 0.0, None)
    density_gain = 0.72 + 0.40 * np.clip(np.log1p(n_points) / np.log(8.0), 0.0, 1.0)
    gain = (0.80 + 0.55 * np.log1p(lifted)) * density_gain
    base = palette * (0.45 + 0.55 * shade)[:, None] * gain[:, None]

    if style.mode == "semantic":
        rgb = base
        mix = np.clip(dyn, 0.0, 1.0) * 0.45
        rgb = rgb * (1 - mix[:, None]) + np.array([1.0, 0.22, 0.28]) * mix[:, None]
        unknown = dominant == int(Label.UNKNOWN)
        rgb[unknown] = np.array([0.28, 0.29, 0.33])
    elif style.mode == "resolution":
        size = np.asarray(snap["size"], dtype=np.float64)
        stops = np.array([0.05, 0.10, 0.25, 0.50])
        cols = np.array([[0.24, 0.78, 1.00], [0.30, 0.90, 0.62], [0.95, 0.86, 0.35], [1.00, 0.45, 0.38]])
        rgb = (
            np.stack([np.interp(size, stops, cols[:, i]) for i in range(3)], axis=-1)
            * (0.75 + 0.25 * shade)[:, None]
        )
    elif style.mode == "elevation":
        t = (height - style.min_height) / max(style.max_height - style.min_height, 1e-6)
        rgb = colormap(t, "turbo") * (0.55 + 0.45 * shade)[:, None]
    elif style.mode == "traversability":
        rgb = np.tile(np.array([0.86, 0.60, 0.24]), (len(height), 1))
        free = trav & (np.abs(dominant - int(Label.ROAD)) < 0.5)
        rgb[free] = np.array([0.18, 0.80, 0.46])
        blocked = height > 0.30
        rgb[blocked] = np.array([0.88, 0.24, 0.26])
        rgb = rgb * (0.75 + 0.25 * shade)[:, None]
    elif style.mode == "density":
        t = np.sqrt(np.log1p(n_points) / max(np.log1p(n_points.max()), 1e-6))
        rgb = colormap(0.15 + 0.85 * t, "viridis")
    elif style.mode == "confidence":
        rgb = colormap(conf, "viridis") * palette * 1.4
        rgb = np.clip(rgb, 0.0, 1.0)
    else:  # dynamic
        rgb = base * 0.35
        mask = dyn > 0.35
        rgb[mask] = np.array([1.0, 0.30, 0.20]) * (0.6 + 0.4 * shade[mask])[:, None]
    del page
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return {"rgb": rgb}


_RING_CACHE: dict[tuple, np.ndarray] = {}


def _ring_overlay(style: RenderStyle, radii: tuple[float, ...]) -> np.ndarray | None:
    key = (style.width, style.height, round(style.extent, 3), tuple(float(r) for r in radii))
    cached = _RING_CACHE.get(key)
    if cached is not None:
        return cached
    w, h = style.width, style.height
    res = 2.0 * style.extent / w
    xs = -style.extent + (np.arange(w) + 0.5) * res
    ys = style.extent - (np.arange(h) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    r = np.sqrt(gx**2 + gy**2)
    mask = np.zeros((h, w), dtype=bool)
    for radius in radii:
        if radius > style.extent * 1.5:
            continue
        mask |= np.abs(r - radius) < res * 0.75
    _RING_CACHE[key] = mask
    return mask


def _ground_backdrop(snapshot: Any, style: RenderStyle, img: np.ndarray, res: float, extent_y: float) -> None:
    """Dim estimated-ground surface under the observed cells (half resolution)."""
    grid = getattr(snapshot, "ground", None)
    if not style.show_ground_layer or grid is None:
        return
    gres = float(getattr(snapshot, "ground_res", 1.0) or 1.0)
    h, w = img.shape[:2]
    sh, sw = max(h // 2, 2), max(w // 2, 2)
    xs = -style.extent + (np.arange(sw) + 0.5) * (2.0 * res)
    ys = extent_y - (np.arange(sh) + 0.5) * (2.0 * res)
    gx = np.clip(((xs + style.extent) / gres).astype(np.int64), 0, grid.shape[1] - 1)
    gy = np.clip(((ys + style.extent) / gres).astype(np.int64), 0, grid.shape[0] - 1)
    sample = np.asarray(grid, dtype=np.float32)[gy[:, None], gx[None, :]]
    known = np.isfinite(sample)
    height = np.where(known, sample, 0.0)
    lifted = np.clip(height, 0.0, 8.0)
    tint = np.stack(
        [
            0.115 + 0.012 * lifted,
            0.125 + 0.014 * lifted,
            np.full_like(lifted, 0.165),
        ],
        axis=-1,
    ).astype(np.float32)
    layer = np.repeat(np.repeat(tint, 2, axis=0), 2, axis=1)[:h, :w]
    mask = np.repeat(np.repeat(known, 2, axis=0), 2, axis=1)[:h, :w]
    img[mask] = layer[mask]


def render_panel(
    snapshot: Any,
    style: RenderStyle,
    foveation_radii: tuple[float, ...] = (10.0, 50.0, 100.0),
    fill: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Render one panel and return ``(H, W, 3)`` uint8."""
    w, h = style.width, style.height
    res = 2.0 * style.extent / w
    extent_y = res * h / 2.0
    bg = np.array(style.background if fill is None else fill, dtype=np.float32) / 255.0
    img = np.tile(bg, (h, w, 1))
    _ground_backdrop(snapshot, style, img, res, extent_y)

    if len(snapshot) == 0:
        if style.show_rings:
            mask = _ring_overlay(style, foveation_radii)
            if mask is not None:
                img[mask] = np.array([0.26, 0.30, 0.38])
        return _finalise(img, style)

    cx = np.asarray(snapshot["cx"], dtype=np.float64)
    cy = np.asarray(snapshot["cy"], dtype=np.float64)
    size = np.asarray(snapshot["size"], dtype=np.float64)
    level = np.asarray(snapshot["level"], dtype=np.intp)
    height = np.asarray(snapshot["height"], dtype=np.float64)

    px = ((cx + style.extent) / res).astype(np.int64)
    py = ((extent_y - cy) / res).astype(np.int64)
    margin = 32
    visible = (px >= -margin) & (px < w + margin) & (py >= -margin) & (py < h + margin)

    shade = None
    if style.hillshade:
        # Compute the shade at half resolution: it is a smooth field, and this
        # keeps the whole frame well inside the real-time budget.
        sw, sh = max(w // 2, 2), max(h // 2, 2)
        zbuf = np.full((sh, sw), np.nan, dtype=np.float32)
        _splat(
            zbuf,
            np.clip(px[visible] // 2, 0, sw - 1),
            np.clip(py[visible] // 2, 0, sh - 1),
            height[visible].astype(np.float32),
            radius=1,
        )
        zbuf = fill_nan_pyramid(zbuf)
        gy, gx = np.gradient(zbuf)
        norm = np.sqrt(gx**2 + gy**2 + 1.0)
        light = np.array([-0.55, -0.65, 0.75])
        light = light / np.linalg.norm(light)
        shade_small = np.clip((-gx * light[0] - gy * light[1] + light[2]) / norm, 0.0, 1.0)
        shade_img = np.repeat(np.repeat(shade_small, 2, axis=0), 2, axis=1)[:h, :w]
        shade_all = np.zeros(len(cx), dtype=np.float32)
        shade_all[visible] = shade_img[np.clip(py[visible], 0, h - 1), np.clip(px[visible], 0, w - 1)]
        shade = shade_all

    colors = np.asarray(_cell_colors(snapshot, style, shade, img)["rgb"])
    order = np.argsort(-size)  # coarse first, fine last
    for lvl in np.unique(level[order]):
        sel = order[level[order] == lvl]
        sel = sel[visible[sel]]
        if sel.size == 0:
            continue
        cell_px = float(size[sel[0]] / res)
        if cell_px <= 1.0:
            # sub-pixel cells: a dense level already covers the screen, so only
            # sparse levels need the extra pixel of dilation to stay visible
            radius = 0 if sel.size > 60_000 else 1
        else:
            radius = int(np.ceil(cell_px / 2.0))
        _splat(img, px[sel], py[sel], colors[sel], radius=radius)

    if style.show_rings:
        mask = _ring_overlay(style, foveation_radii)
        if mask is not None and mask.any():
            img[mask] = img[mask] * 0.35 + np.array([0.42, 0.46, 0.55]) * 0.65

    if style.show_ego:
        ex = int((style.ego_xy[0] + style.extent) / res)
        ey = int((extent_y - style.ego_xy[1]) / res)
        rad = int(max(6, w / 120.0)) + 1
        y0, y1 = max(0, ey - rad), min(h, ey + rad + 1)
        x0, x1 = max(0, ex - rad), min(w, ex + rad + 1)
        if y1 > y0 and x1 > x0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            disc = (xx - ex) ** 2 + (yy - ey) ** 2 <= rad**2
            img[y0:y1, x0:x1][disc] = np.array([0.95, 0.95, 1.0])
            hole = (xx - ex) ** 2 + (yy - ey) ** 2 <= max(2, rad // 2) ** 2
            img[y0:y1, x0:x1][hole] = np.array([0.10, 0.12, 0.18])

    if style.show_scale_bar:
        bar_px = int(min(max(10.0 / res, 20), w * 0.25))
        x0, y0 = 18, h - 22
        img[y0 : y0 + 4, x0 : x0 + bar_px] = np.array([0.90, 0.92, 0.96])
        img[y0 - 4 : y0 + 8, x0 : x0 + 2] = np.array([0.90, 0.92, 0.96])
        img[y0 - 4 : y0 + 8, x0 + bar_px - 2 : x0 + bar_px] = np.array([0.90, 0.92, 0.96])
    return _finalise(img, style)


def _finalise(img: np.ndarray, style: RenderStyle) -> np.ndarray:
    if style.mode == "elevation":
        pass
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_map(
    snapshot: Any,
    style: RenderStyle | None = None,
    foveation_radii: tuple[float, ...] = (10.0, 50.0, 100.0),
) -> np.ndarray:
    return render_panel(snapshot, style or RenderStyle(), foveation_radii)


def encode_png(image: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", optimize=False, compress_level=1)
    return buf.getvalue()


def save_png(image: np.ndarray, path: str) -> None:
    from PIL import Image

    Image.fromarray(image).save(path)


__all__ = [
    "MODES",
    "RenderStyle",
    "colormap",
    "encode_png",
    "render_map",
    "render_panel",
    "save_png",
]
