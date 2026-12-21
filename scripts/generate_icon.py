from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ICONSET_SPECS = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]


def _render_master_icon(size: int = 1024) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    margin = int(size * 0.08)
    box_size = size - 2 * margin
    radius = int(box_size * 0.225)

    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bg_px = bg.load()
    for y in range(size):
        ty = y / max(size - 1, 1)
        for x in range(size):
            tx = x / max(size - 1, 1)
            t = 0.55 * ty + 0.45 * tx
            r = int(255 - 24 * t)
            g = int(106 - 68 * t)
            b = int(152 - 58 * t)
            bg_px[x, y] = (r, g, b, 255)

    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=radius,
        fill=255,
    )
    canvas.paste(bg, (0, 0), mask)

    # Crisp parametric heart centered inside the rounded square.
    heart = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    heart_draw = ImageDraw.Draw(heart)
    pts: list[tuple[float, float]] = []
    cx = size * 0.5
    cy = size * 0.48
    scale = size * 0.0172
    steps = 180
    for i in range(steps):
        ang = (2.0 * math.pi * i) / steps
        hx = 16.0 * (math.sin(ang) ** 3)
        hy = -(
            13.0 * math.cos(ang)
            - 5.0 * math.cos(2.0 * ang)
            - 2.0 * math.cos(3.0 * ang)
            - math.cos(4.0 * ang)
        )
        pts.append((cx + hx * scale, cy + hy * scale))
    heart_draw.polygon(pts, fill=(255, 255, 255, 245))
    canvas = Image.alpha_composite(canvas, heart)
    return canvas


def build_icns(output_icns: Path) -> None:
    master = _render_master_icon(1024)
    output_icns.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        iconset_dir = Path(tmpdir) / "AppIcon.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)
        for filename, px in ICONSET_SPECS:
            resized = master.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset_dir / filename, format="PNG")
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(output_icns)],
            check=True,
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: generate_icon.py <output.icns>")
    build_icns(Path(sys.argv[1]))
