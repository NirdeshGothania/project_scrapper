"""
Homish floor-plan icon library (flat, light-grey, house style).

Every icon is drawn in its own frame, in FEET:
    x in [0, w]  along the wall it backs onto
    y in [0, d]  away from that wall (y = 0 is the back: bed head, sofa back, WC tank, counter wall)
and returned as primitives ("poly" = closed filled shape, "line" = open stroke) with a style name.
`place()` maps an icon into the scene: centre, size in px, and rotation (0 = back towards -y / the
wall above, 90 = wall to the right, 180 = wall below, 270 = wall to the left).

The same primitives feed the PNG and the SVG renderer, and tools/export_icons.py writes every icon
to assets/floorplan_icons/ as SVG plus a contact sheet.
"""

from __future__ import annotations

import math
from typing import Callable

Prim = tuple[str, list[tuple[float, float]], str]          # (kind, points, style)

# style -> (fill RGB or None, stroke RGB or None, stroke width in output px at 2048)
STYLES: dict[str, tuple] = {
    "white": ((255, 255, 255), (150, 150, 150), 1.3),
    "light": ((243, 243, 241), (155, 155, 155), 1.3),
    "fill": ((228, 228, 226), (150, 150, 150), 1.3),
    "dark": ((206, 206, 204), (140, 140, 140), 1.3),
    "line": (None, (160, 160, 160), 1.1),
    "thin": (None, (185, 185, 185), 0.9),
    "plant": ((198, 226, 212), (120, 170, 145), 1.1),
    "pot": ((226, 214, 200), (170, 150, 130), 1.1),
    "water": ((236, 244, 248), (150, 170, 180), 1.1),
}


# ---------------------------------------------------------------------------------------------- shapes
def rect(x0, y0, x1, y1, style="fill") -> Prim:
    return ("poly", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], style)


def rrect(x0, y0, x1, y1, r, style="fill", n=4) -> Prim:
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    if r <= 1e-6:
        return rect(x0, y0, x1, y1, style)
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return ("poly", pts, style)


def ellipse(cx, cy, rx, ry, style="white", n=28, closed=True) -> Prim:
    pts = [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return ("poly", pts, style) if closed else ("line", pts + [pts[0]], style)


def line(*pts, style="line") -> Prim:
    return ("line", list(pts), style)


def _sub(prims: list[Prim], x0, y0, w, d, rot) -> list[Prim]:
    """Place a child icon (drawn in its own w x d frame) at (x0, y0) of the parent, rotated."""
    out = []
    for kind, pts, st in prims:
        q = []
        for x, y in pts:
            if rot == 0:
                X, Y = x, y
            elif rot == 180:
                X, Y = w - x, d - y
            elif rot == 90:                      # child back to the right
                X, Y = d - y, x
            else:                                # 270: child back to the left
                X, Y = y, w - x
            q.append((x0 + X, y0 + Y))
        out.append((kind, q, st))
    return out


def _size(rot, w, d):
    return (w, d) if rot in (0, 180) else (d, w)


# ---------------------------------------------------------------------------------------------- icons
def bed(w, d):
    """Double bed if w >= 4.2 ft, else single. Head at the back."""
    p: list[Prim] = [rrect(0, 0, w, d, 0.15, "white"), rect(0, 0, w, min(0.4, d * 0.07), "dark")]
    n = 2 if w >= 4.2 else 1
    pw = (w - 0.4 - 0.25 * (n - 1)) / n
    for i in range(n):
        x = 0.2 + i * (pw + 0.25)
        p.append(rrect(x, 0.55, x + pw, 1.45, 0.25, "light"))
    p.append(rect(0.08, 1.85, w - 0.08, d - 0.08, "fill"))
    p.append(line((0.08, 2.25), (w - 0.08, 2.25)))
    fold = min(1.4, w * 0.3)
    p.append(("poly", [(w - 0.08, 1.85), (w - 0.08 - fold, 1.85), (w - 0.08, 1.85 + fold)], "light"))
    return p


def side_table(w, d):
    r = min(w, d) * 0.28
    return [rrect(0, 0, w, d, 0.1, "fill"), ellipse(w / 2, d / 2, r, r, "white")]


def wardrobe(w, d):
    p: list[Prim] = [rect(0, 0, w, d, "light"), line((0, d - 0.12), (w, d - 0.12), style="thin")]
    n = max(1, round(w / 2.0))
    pw = w / n
    for i in range(n):
        x0, x1 = i * pw, (i + 1) * pw
        if i:
            p.append(line((x0, 0), (x0, d)))
        p.append(line((x0 + pw * 0.3, d * 0.72), (x0 + pw * 0.5, d * 0.3), (x1 - pw * 0.3, d * 0.72)))   # V points to the wall
    return p


def sofa(w, d):
    arm = min(0.55, w * 0.15)
    p: list[Prim] = [rrect(0, 0, w, d, 0.3, "fill"), rrect(arm, 0.08, w - arm, d * 0.32, 0.15, "dark")]
    n = max(1, round((w - 2 * arm) / 2.1))
    cw = (w - 2 * arm) / n
    for i in range(n):
        x = arm + i * cw
        p.append(rrect(x + 0.06, d * 0.34, x + cw - 0.06, d - 0.1, 0.2, "light"))
    return p


def armchair(w, d):
    return sofa(w, d)


def coffee_table(w, d):
    return [rrect(0, 0, w, d, 0.2, "light"), rrect(w * 0.15, d * 0.15, w * 0.85, d * 0.85, 0.15, "fill")]


def sofa_set(w, d):
    """3-seater against the back, armchairs at both ends facing in, coffee table in the middle."""
    sd = min(3.0, max(2.3, d * 0.3))
    a = min(2.8, max(2.0, w * 0.26))
    sl = max(3.0, w - 2 * a - 0.6)
    p = _sub(sofa(sl, sd), (w - sl) / 2, 0, sl, sd, 0)
    ay = min(sd + 0.4, max(0.0, d - a))
    p += _sub(armchair(a, a), 0, ay, a, a, 270)
    p += _sub(armchair(a, a), w - a, ay, a, a, 90)
    tw, td = max(1.5, sl * 0.55), max(1.2, min(2.4, (d - sd) * 0.45))
    p.append(rrect(w / 2 - tw / 2, sd + 0.9, w / 2 + tw / 2, sd + 0.9 + td, 0.2, "light"))
    return p


def chair(w, d):
    return [rrect(0, 0, w, d, min(w, d) * 0.35, "light"), line((w * 0.15, d * 0.18), (w * 0.85, d * 0.18))]


def dining_set(w, d, seats: int = 6):
    c = min(1.6, max(1.1, d * 0.22))
    p: list[Prim] = []
    n = max(1, seats // 2)
    tx0, tx1, ty0, ty1 = c * 0.5, w - c * 0.5, c * 0.85, d - c * 0.85
    span = (tx1 - tx0) / n
    for i in range(n):
        cx = tx0 + span * (i + 0.5)
        p += _sub(chair(c, c), cx - c / 2, 0, c, c, 0)
        p += _sub(chair(c, c), cx - c / 2, d - c, c, c, 180)
    p.append(rect(tx0, ty0, tx1, ty1, "fill"))
    return p


def wc(w, d):
    return [rrect(0.08, 0, w - 0.08, d * 0.3, 0.1, "white"),
            ellipse(w / 2, d * 0.62, w * 0.42, d * 0.36, "white"),
            ellipse(w / 2, d * 0.64, w * 0.28, d * 0.24, "thin", closed=False)]


def basin(w, d):
    return [rect(0, 0, w, d, "light"), ellipse(w / 2, d * 0.55, w * 0.34, d * 0.3, "white"),
            ellipse(w / 2, d * 0.18, 0.08, 0.08, "line", n=10)]


def shower(w, d):
    return [rect(0, 0, w, d, "white"), line((0, d), (w, 0), style="line"),
            ellipse(w * 0.5, d * 0.5, 0.12, 0.12, "thin", n=12, closed=False)]


def counter(w, d):
    return [rect(0, 0, w, d, "light"), line((0, d - 0.1), (w, d - 0.1), style="thin")]


def sink(w, d):
    p: list[Prim] = [rrect(0, 0.15, w, d - 0.1, 0.1, "white")]
    bw = w * 0.5
    p.append(rrect(0.15, 0.35, bw - 0.05, d - 0.3, 0.15, "water"))
    for i in range(5):                                         # drain board ribs
        x = bw + 0.2 + i * (w - bw - 0.4) / 4
        p.append(line((x, 0.4), (x, d - 0.35), style="thin"))
    return p


def hob(w, d):
    p: list[Prim] = [rrect(0, 0.1, w, d - 0.1, 0.1, "dark")]
    r = min(w, d) * 0.16
    for fx in (0.28, 0.72):
        for fy in (0.32, 0.68):
            p.append(ellipse(w * fx, d * fy, r, r, "white", n=18))
            p.append(ellipse(w * fx, d * fy, r * 0.45, r * 0.45, "thin", n=12, closed=False))
    return p


def washing_machine(w, d):
    r = min(w, d) * 0.32
    return [rrect(0, 0, w, d, 0.15, "white"), ellipse(w / 2, d * 0.55, r, r, "water"),
            line((w * 0.15, d * 0.12), (w * 0.5, d * 0.12), style="thin")]


def tv_unit(w, d):
    return [rect(0, 0, w, d, "fill"), line((w * 0.15, d * 0.25), (w * 0.85, d * 0.25), style="line")]


def desk(w, d):
    c = min(1.5, w * 0.4)
    return [rect(0, 0, w, d * 0.55, "fill")] + _sub(chair(c, c), w / 2 - c / 2, d - c, c, c, 180)


def plant(w, d):
    r = min(w, d) / 2
    p: list[Prim] = [ellipse(w / 2, d / 2, r * 0.55, r * 0.55, "pot", n=20)]
    for i in range(6):
        a = 2 * math.pi * i / 6
        cx, cy = w / 2 + math.cos(a) * r * 0.5, d / 2 + math.sin(a) * r * 0.5
        p.append(_leaf(cx, cy, r * 0.5, r * 0.22, a))
    p.append(ellipse(w / 2, d / 2, r * 0.22, r * 0.22, "plant", n=12))
    return p


def _leaf(cx, cy, rx, ry, a, n=14) -> Prim:
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
    return ("poly", pts, "plant")


ICONS: dict[str, Callable[..., list[Prim]]] = {
    "bed": bed, "side_table": side_table, "wardrobe": wardrobe, "sofa": sofa, "armchair": armchair,
    "coffee_table": coffee_table, "sofa_set": sofa_set, "chair": chair, "dining_set": dining_set, "wc": wc,
    "basin": basin, "shower": shower, "counter": counter, "sink": sink, "hob": hob,
    "washing_machine": washing_machine, "tv_unit": tv_unit, "desk": desk, "plant": plant,
}

# typical sizes (w along the wall, d away from it) in feet - used by the library sheet and as defaults
DEFAULT_SIZE: dict[str, tuple[float, float]] = {
    "bed": (5.0, 6.75), "side_table": (1.5, 1.5), "wardrobe": (6.0, 2.0), "sofa": (6.5, 2.8),
    "armchair": (2.6, 2.6), "coffee_table": (3.0, 1.8), "sofa_set": (10.0, 8.0), "chair": (1.5, 1.5),
    "dining_set": (6.0, 5.0), "wc": (1.5, 2.3), "basin": (2.0, 1.6), "shower": (3.0, 3.0),
    "counter": (6.0, 2.0), "sink": (3.0, 1.8), "hob": (2.0, 1.8), "washing_machine": (2.0, 2.0),
    "tv_unit": (5.0, 1.3), "desk": (3.5, 3.2), "plant": (1.3, 1.3),
}


def shapes(icon: str, w_ft: float, d_ft: float, params: dict | None = None) -> list[Prim]:
    fn = ICONS[icon]
    if icon == "dining_set":
        return fn(w_ft, d_ft, int((params or {}).get("seats", 6)))
    return fn(w_ft, d_ft)


def place(icon: str, cx: float, cy: float, w_px: float, d_px: float, rot: int, ppf: float,
          params: dict | None = None) -> list[Prim]:
    """Icon -> primitives in scene px. w_px/d_px: size along / away from the wall; rot in {0,90,180,270}."""
    ppf = max(1e-6, ppf)
    w, d = w_px / ppf, d_px / ppf
    out = []
    for kind, pts, st in shapes(icon, w, d, params):
        q = []
        for x, y in pts:
            u, v = (x - w / 2) * ppf, (y - d / 2) * ppf
            if rot == 0:
                X, Y = cx + u, cy + v
            elif rot == 180:
                X, Y = cx - u, cy - v
            elif rot == 90:
                X, Y = cx - v, cy + u
            else:
                X, Y = cx + v, cy - u
            q.append((X, Y))
        out.append((kind, q, st))
    return out


def svg_symbol(icon: str, scale: float = 20.0, params: dict | None = None) -> str:
    """Stand-alone SVG of one icon at its default size (scale px per ft) - for the icon library."""
    w, d = DEFAULT_SIZE[icon]
    W, H = w * scale + 8, d * scale + 8
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}">']
    for kind, pts, st in shapes(icon, w, d, params):
        fill, stroke, sw = STYLES[st]
        p = " ".join(f"{x * scale + 4:.1f},{y * scale + 4:.1f}" for x, y in pts)
        f = "#%02X%02X%02X" % fill if (kind == "poly" and fill) else "none"
        s = ' stroke="#%02X%02X%02X" stroke-width="%.1f" stroke-linejoin="round"' % (*stroke, sw) if stroke else ""
        tag = "polygon" if kind == "poly" else "polyline"
        out.append(f'<{tag} points="{p}" fill="{f}"{s}/>')
    out.append("</svg>")
    return "\n".join(out)
