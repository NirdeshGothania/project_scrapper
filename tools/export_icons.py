"""
Export the Homish floor-plan icon library (homish_enrich/cv/icons.py) for review and design work.

    python tools/export_icons.py            # -> assets/floorplan_icons/<icon>.svg + icons_sheet.png

The renderer draws icons from code, not from these files - this is the library's visible catalogue.
Change an icon in icons.py, re-run this, and bump [floorplans] prompt_version to redraw plans.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from homish_enrich.cv.icons import DEFAULT_SIZE, ICONS, STYLES, shapes, svg_symbol  # noqa: E402


def block_library() -> str:
    """All icons as DXF blocks, laid out in a grid with one INSERT each and a TEXT caption."""
    from homish_enrich.cv.icons import META
    from homish_enrich.cv.scene import Fixture, Scene, TextBlock
    from homish_enrich.cv.dxf import scene_to_dxf
    ppf = 12.0                                           # 1 px = 1 inch
    sc = Scene(width=1000, height=1000, px_per_ft=ppf)
    col = 0
    x = y = 0.0
    rowh = 0.0
    for name in ICONS:
        w, d = META[name]["size"]
        W, D = w * ppf, d * ppf
        if col == 5:
            col, x, y, rowh = 0, 0.0, y + rowh + 3 * ppf, 0.0
        sc.fixtures.append(Fixture(room_id=None, icon=name, cx=x + W / 2, cy=y + D / 2, w=W, d=D, rot=0))
        sc.texts.append(TextBlock(id=name, label=name, label_box=[x, y + D + 6, x + W, y + D + 16]))
        x += max(W, 10 * ppf) + 2 * ppf
        rowh = max(rowh, D + 20)
        col += 1
    return scene_to_dxf(sc, textures=False)


def main() -> int:
    out = ROOT / "assets" / "floorplan_icons"
    out.mkdir(parents=True, exist_ok=True)
    for name in ICONS:
        (out / f"{name}.svg").write_text(svg_symbol(name), encoding="utf-8")
    # contact sheet
    scale, cell = 22, 300
    cols = 5
    rows = (len(ICONS) + cols - 1) // cols
    ss = 3
    sheet = Image.new("RGB", (cols * cell * ss, rows * cell * ss), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16 * ss)
    except OSError:
        font = ImageFont.load_default()
    for i, name in enumerate(ICONS):
        w, h = DEFAULT_SIZE[name]
        f = min(scale, (cell - 70) / max(w, h))
        ox = (i % cols) * cell + (cell - w * f) / 2
        oy = (i // cols) * cell + 20 + (cell - 60 - h * f) / 2
        for kind, pts, st in shapes(name, w, h):
            fill, stroke, sw = STYLES[st]
            q = [((x * f + ox) * ss, (y * f + oy) * ss) for x, y in pts]
            if kind == "poly":
                d.polygon(q, fill=fill)
                if stroke:
                    d.line(q + [q[0]], fill=stroke, width=max(1, int(sw * ss)), joint="curve")
            else:
                d.line(q, fill=stroke, width=max(1, int(sw * ss)), joint="curve")
        d.text((((i % cols) * cell + cell / 2) * ss, ((i // cols) * cell + cell - 22) * ss), name,
               font=font, fill=(90, 90, 90), anchor="mm")
    sheet = sheet.resize((cols * cell, rows * cell), Image.LANCZOS)
    sheet.save(out / "icons_sheet.png")
    # metadata + a CAD block library (every icon as a DXF BLOCK at its default size, one INSERT each)
    import json
    from homish_enrich.cv.icons import META
    (out / "library.json").write_text(json.dumps(
        {n: {**META[n], "size_ft": list(META[n]["size"]), "svg": f"{n}.svg"} for n in ICONS}, indent=2,
        default=list), encoding="utf-8")
    (out / "homish_icons.dxf").write_text(block_library(), encoding="ascii")
    print(f"wrote {len(ICONS)} icons, icons_sheet.png, library.json and homish_icons.dxf to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
