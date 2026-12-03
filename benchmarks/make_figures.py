"""Generate the documentation figures (no plotting library required)."""
# ruff: noqa: E402 - src is added to sys.path before importing the package

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fovea_lidar.config import AppConfig  # noqa: E402
from fovea_lidar.labels import NAMES, NUM_CLASSES, PALETTE  # noqa: E402
from fovea_lidar.pipeline import FoveaPipeline  # noqa: E402
from fovea_lidar.sim.sources import SyntheticSource  # noqa: E402
from fovea_lidar.viz.render import RenderStyle, render_map, save_png  # noqa: E402
from fovea_lidar.viz.report import _font  # noqa: E402

OUT = ROOT / "docs" / "assets"
BG = (10, 12, 17)
FG = (232, 238, 248)
MUTED = (150, 160, 178)


def run_scene(frames: int = 14, **overrides) -> tuple[object, AppConfig]:
    cfg = AppConfig().replace(**overrides)
    pipe = FoveaPipeline(cfg)
    source = SyntheticSource(cfg.source)
    result = None
    for _ in range(frames):
        result = pipe.process(source.next())
    assert result is not None
    return result, cfg


def modes_gallery(result, cfg: AppConfig) -> None:
    modes = ["semantic", "resolution", "elevation", "traversability", "density", "confidence", "dynamic"]
    titles = {
        "semantic": "semantic layers",
        "resolution": "cell size (foveation)",
        "elevation": "elevation",
        "traversability": "drivable / blocked",
        "density": "points per cell",
        "confidence": "semantic confidence",
        "dynamic": "dynamic evidence",
    }
    panel, gap, header = 460, 12, 84
    cols = 4
    rows = int(np.ceil(len(modes) / cols))
    width = 24 * 2 + cols * panel + (cols - 1) * gap
    height = header + rows * (panel + 34) + 20
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), "Fovea-Lidar render modes", font=_font(28), fill=FG)
    stats = result.snapshot.stats
    draw.text(
        (24, 54),
        f"{stats['n_cells']:,} cells | mean cell {stats['mean_cell_size_m']:.2f} m | "
        f"{stats['memory_bytes'] / 1024:,.0f} KiB | {stats['compression_vs_uniform']:.1f}x smaller than uniform 5 cm",
        font=_font(14),
        fill=MUTED,
    )
    for i, mode in enumerate(modes):
        style = RenderStyle(width=panel, height=panel, extent=70.0, mode=mode,
                            ego_xy=tuple(result.stats["ego_local"]))
        img = Image.fromarray(render_map(result.snapshot, style, tuple(cfg.foveation.radii)))
        r, c = divmod(i, cols)
        x = 24 + c * (panel + gap)
        y = header + r * (panel + 34)
        canvas.paste(img, (x, y))
        draw.text((x + 2, y + panel + 8), titles[mode], font=_font(15), fill=MUTED)
    canvas.save(OUT / "modes.png")
    print("wrote", OUT / "modes.png")


def memory_chart(result) -> None:
    stats = result.snapshot.stats
    values = [
        ("foveated 2.5D map", stats["memory_bytes"], (90, 200, 255)),
        ("uniform 2.5D @ 5 cm", stats["uniform_bytes"], (255, 190, 90)),
        ("uniform 3D @ 5 cm", stats["voxel3d_bytes"], (255, 110, 110)),
    ]
    width, height = 900, 320
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), "Memory footprint for the same 200 m x 200 m x 9 m volume", font=_font(22), fill=FG)
    max_log = np.log10(max(v for _, v, _ in values))
    for i, (label, value, color) in enumerate(values):
        y = 80 + i * 74
        draw.text((24, y), label, font=_font(16), fill=MUTED)
        draw.text((24, y + 22), f"{value / 2**20:.1f} MiB" if value < 2**30 else f"{value / 2**30:.2f} GiB",
                  font=_font(15), fill=FG)
        bar_w = int((np.log10(max(value, 1)) / max_log) * (width - 320))
        draw.rounded_rectangle([260, y + 6, 260 + max(bar_w, 3), y + 32], radius=6, fill=color)
    factor_u = stats["compression_vs_uniform"]
    factor_v = stats["compression_vs_voxel3d"]
    draw.text((24, height - 40), f"{factor_u:.1f}x smaller than the uniform 2.5D grid  |  "
              f"{factor_v:,.0f}x smaller than the uniform 3D grid", font=_font(15), fill=(120, 230, 180))
    canvas.save(OUT / "memory.png")
    print("wrote", OUT / "memory.png")


def legend_strip() -> None:
    width, height = 900, 92
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 14), "Semantic classes", font=_font(18), fill=FG)
    x = 24
    for i in range(NUM_CLASSES):
        y = 52
        draw.rounded_rectangle([x, y, x + 16, y + 16], radius=4, fill=tuple(PALETTE[i].tolist()))
        draw.text((x + 22, y + 1), NAMES[i], font=_font(13), fill=MUTED)
        x += 26 + int(draw.textlength(NAMES[i], font=_font(13))) + 18
        if x > width - 100:
            x = 24
            y += 26
    canvas.save(OUT / "legend.png")
    print("wrote", OUT / "legend.png")


def foveation_schedule(cfg: AppConfig) -> None:
    from fovea_lidar.grid.foveation import FoveationLevels

    fov = FoveationLevels(cfg.foveation)
    size = 720
    canvas = Image.new("RGB", (size, size), BG)
    draw = ImageDraw.Draw(canvas)
    centre = size // 2
    scale = (size / 2 - 24) / fov.max_range
    colours = [(70, 160, 255), (70, 220, 190), (255, 170, 70), (255, 90, 110)]
    levels = list(fov.levels)[::-1]
    for i, lv in enumerate(levels):
        r = lv.outer_radius * scale
        draw.ellipse([centre - r, centre - r, centre + r, centre + r],
                     outline=colours[i % len(colours)], width=2)
        label = f"{lv.outer_radius:.0f} m / {lv.cell_size * 100:.0f} cm cells"
        draw.text((centre + 8, centre - r - 18), label, font=_font(14), fill=colours[i % len(colours)])
    draw.ellipse([centre - 4, centre - 4, centre + 4, centre + 4], fill=(255, 255, 255))
    draw.text((16, size - 30), "dense cells: "
              f"{fov.dense_cell_count():,} (uniform 5 cm would be "
              f"{int((2 * fov.max_range / 0.05) ** 2):,})", font=_font(15), fill=MUTED)
    canvas.save(OUT / "foveation_schedule.png")
    print("wrote", OUT / "foveation_schedule.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result, cfg = run_scene(
        14,
        **{
            "source.beams": 32,
            "source.azimuth_bins": 1024,
            "dashboard.width": 900,
            "dashboard.height": 900,
        },
    )
    modes_gallery(result, cfg)
    memory_chart(result)
    legend_strip()
    foveation_schedule(cfg)
    save_png(
        render_map(result.snapshot, RenderStyle(extent=70.0, ego_xy=tuple(result.stats["ego_local"])),
                   tuple(cfg.foveation.radii)),
        str(OUT / "map.png"),
    )
    print("wrote", OUT / "map.png")


if __name__ == "__main__":
    main()
