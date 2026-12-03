"""Compose a shareable multi-panel report image (Pillow only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..labels import NAMES, NUM_CLASSES, PALETTE
from .render import RenderStyle, render_panel

_PANEL_TITLES = {
    "semantic": "Semantic 2.5D map",
    "resolution": "Cell size (foveation)",
    "elevation": "Elevation (m)",
    "traversability": "Drivable / blocked",
    "density": "Points per cell",
    "confidence": "Semantic confidence",
    "dynamic": "Dynamic objects",
}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def compose_report(
    snapshot: object,
    out_path: str | Path,
    modes: tuple[str, ...] = ("semantic", "elevation", "traversability"),
    extent: float = 100.0,
    foveation_radii: tuple[float, ...] = (10.0, 50.0, 100.0),
    title: str = "Fovea-Lidar - foveated 2.5D semantic map",
    stats: dict[str, object] | None = None,
    width: int = 1560,
    legend: bool = True,
) -> np.ndarray:
    """Render ``modes`` side by side with a title, metrics and a class legend."""
    stats = stats or getattr(snapshot, "stats", {}) or {}
    pad, gap, header, footer = 24, 18, 92, 150 if legend else 96
    panel = (width - 2 * pad - gap * (len(modes) - 1)) // len(modes)
    height = header + panel + footer + pad
    canvas = Image.new("RGB", (width, height), (10, 12, 17))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 22), title, font=_font(30), fill=(236, 240, 248))
    mem = float(stats.get("memory_bytes", 0) or 0) / 1024.0  # type: ignore[arg-type]
    mean_cell = float(stats.get("mean_cell_size_m", 0) or 0)  # type: ignore[arg-type]
    n_cells = int(stats.get("n_cells", 0) or 0)  # type: ignore[arg-type]
    comp = float(stats.get("compression_vs_uniform", 0) or 0)  # type: ignore[arg-type]
    frame_idx = int(stats.get("frame_index", 0) or 0)  # type: ignore[arg-type]
    subtitle = (
        f"cells {n_cells:,}  |  mean cell {mean_cell:.2f} m  |  "
        f"map memory {mem:,.0f} KiB  |  "
        f"{comp:.1f}x smaller than a uniform 5 cm grid  |  "
        f"frame {frame_idx}"
    )
    draw.text((pad, 60), subtitle, font=_font(15), fill=(150, 160, 178))

    for i, mode in enumerate(modes):
        x = pad + i * (panel + gap)
        y = header
        img = render_panel(
            snapshot,
            RenderStyle(width=panel, height=panel, extent=extent, mode=mode, show_rings=True),
            foveation_radii,
        )
        panel_img = Image.fromarray(img)
        canvas.paste(panel_img, (x, y))
        draw.rectangle([x - 1, y - 1, x + panel, y + panel], outline=(46, 52, 66))
        draw.text((x, y + panel + 8), _PANEL_TITLES.get(mode, mode), font=_font(17), fill=(206, 214, 228))

    if legend:
        ly = header + panel + 42
        draw.text((pad, ly), "Classes", font=_font(16), fill=(206, 214, 228))
        lx = pad
        row = ly + 28
        for idx in range(NUM_CLASSES):
            colour = tuple(int(c) for c in PALETTE[idx])
            draw.rectangle([lx, row, lx + 14, row + 14], fill=colour)
            draw.text((lx + 20, row), NAMES[idx], font=_font(14), fill=(178, 186, 200))
            lx += 20 + int(draw.textlength(NAMES[idx], font=_font(14))) + 26
            if lx > width - 160:
                lx = pad
                row += 24
        gy = row + 34
        draw.text(
            (pad, gy),
            "Fine cells (5 cm) inside 10 m, 10 cm to 50 m, 50 cm to 100 m - one nested, gap-free tiling.",
            font=_font(14),
            fill=(140, 150, 168),
        )

    image = np.asarray(canvas)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return image


__all__ = ["compose_report"]
