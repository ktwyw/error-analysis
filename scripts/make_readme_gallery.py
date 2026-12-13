"""Gallery images of README.md: single panels cut from the figures stored in the executed notebooks.

Output: docs/images/gallery_chNN.png.
Run from anywhere:  python scripts/make_readme_gallery.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

# chapter -> (row, column) of the panel in the chapter's 2-by-2 figure
PANELS = {5: (1, 0), 14: (0, 0), 17: (1, 1), 19: (0, 1), 24: (1, 0), 26: (1, 0)}


def gutter(img: Image.Image, axis: int) -> int:
    """Locate the blank gutter strip between panels along x (axis=0) or y (axis=1)."""
    blank = (np.asarray(img.convert("L")) > 250).all(axis=axis)
    lo, hi = int(0.38 * blank.size), int(0.62 * blank.size)
    runs = []
    start = None
    for i in range(lo, hi + 1):
        if blank[i] and start is None:
            start = i
        if start is not None and (not blank[i] or i == hi):
            runs.append((i - start, (start + i) // 2))
            start = None
    if not runs:
        return blank.size // 2
    return max(runs)[1] if axis == 0 else runs[-1][1]


def main() -> None:
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for chapter, (row, col) in PANELS.items():
        nb_path = sorted((ROOT / "notebooks").glob(f"*/{chapter:02d}_*.ipynb"))[0]
        with nb_path.open("r", encoding="utf-8") as fh:
            nb = json.load(fh)
        pngs = [
            o["data"]["image/png"]
            for c in nb["cells"]
            if c["cell_type"] == "code"
            for o in c.get("outputs", [])
            if "image/png" in o.get("data", {})
        ]
        img = Image.open(io.BytesIO(base64.b64decode(pngs[-1]))).convert("RGB")
        xc, yc = gutter(img, axis=0), gutter(img, axis=1)
        box = (
            0 if col == 0 else xc,
            0 if row == 0 else yc,
            xc if col == 0 else img.width,
            yc if row == 0 else img.height,
        )
        panel = img.crop(box)
        bbox = ImageOps.invert(panel).getbbox()
        if bbox is not None:
            panel = panel.crop(bbox)
        panel = ImageOps.expand(panel, border=24, fill="white")
        panel = panel.resize((800, round(panel.height * 800 / panel.width)), Image.Resampling.LANCZOS)
        panel.save(out_dir / f"gallery_ch{chapter:02d}.png", optimize=True)
    print(f"wrote {len(PANELS)} gallery images")


if __name__ == "__main__":
    main()
