"""
Homish floor-plan icon library (flat, light-grey house style), v2.

Every icon is drawn in its own frame, in FEET:
    x in [0, w]  along the wall it backs onto
    y in [0, d]  away from that wall (y = 0 is the back: bed head, sofa back, WC tank, counter wall)
and returned as primitives - ("poly", points, style) closed filled shapes and ("line", points, style)
open strokes. `place()` maps an icon into the scene (centre, size in px, rotation 0 / 90 / 180 / 270 =
wall above / right / below / left). The PNG renderer, the SVG renderer and the DXF exporter all draw
from the same primitives, so the three never disagree.

META describes each icon: category, CAD layer (AIA naming, as CADCraft's sample plans use), default
size and the rooms it belongs in. tools/export_icons.py writes the catalogue: one SVG per icon, a
contact sheet, library.json and a DXF block library (homish_icons.dxf).
"""

from __future__ import annotations

import math
from typing import Callable

Prim = tuple[str, list[tuple[float, float]], str]          # (kind, points, style)

# style -> (fill RGB or None, stroke RGB or None, stroke width in output px at 2048)
STYLES: dict[str, tuple] = {
    "white": ((255, 255, 255), (148, 148, 148), 1.3),
    "light": ((244, 244, 242), (152, 152, 152), 1.3),
    "fill": ((229, 229, 227), (146, 146, 146), 1.3),
    "dark": ((207, 207, 205), (136, 136, 136), 1.3),
    "soft": ((236, 236, 234), None, 0.0),                    # a fill without outline (cushion shading)
    "line": (None, (158, 158, 158), 1.1),
    "thin": (None, (186, 186, 186), 0.9),
    "plant": ((196, 225, 211), (118, 168, 143), 1.0),
    "plant2": ((176, 214, 196), (108, 158, 133), 1.0),
    "pot": ((228, 216, 202), (168, 148, 128), 1.0),
    "water": ((235, 243, 247), (148, 168, 178), 1.1),
    "rug": ((238, 238, 236), (200, 200, 198), 1.0),
}


# ---------------------------------------------------------------------------------------------- shapes
def rect(x0, y0, x1, y1, style="fill") -> Prim:
    return ("poly", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], style)


def rrect(x0, y0, x1, y1, r, style="fill", n=5) -> Prim:
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    if r <= 1e-6:
        return rect(x0, y0, x1, y1, style)
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return ("poly", pts, style)


def ellipse(cx, cy, rx, ry, style="white", n=32, closed=True) -> Prim:
    pts = [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return ("poly", pts, style) if closed else ("line", pts + [pts[0]], style)


def arc(cx, cy, r, a0, a1, style="line", n=16) -> Prim:
    return ("line", [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                      cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)], style)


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


# ---------------------------------------------------------------------------------------------- bedroom
def bed(w, d):
    """Double bed if w >= 4.2 ft, else single. Head at the back."""
    hb = min(0.45, d * 0.07)
    p: list[Prim] = [rrect(0, 0, w, d, 0.18, "white"), rrect(0, 0, w, hb, 0.12, "dark")]
    n = 2 if w >= 4.2 else 1
    pw = (w - 0.45 - 0.25 * (n - 1)) / n
    for i in range(n):
        x = 0.225 + i * (pw + 0.25)
        p.append(rrect(x, hb + 0.2, x + pw, hb + 1.15, 0.28, "light"))
        p.append(line((x + 0.15, hb + 0.68), (x + pw - 0.15, hb + 0.68), style="thin"))
    top = hb + 1.45
    p.append(rrect(0.08, top, w - 0.08, d - 0.08, 0.12, "fill"))
    p.append(line((0.08, top + 0.45), (w - 0.08, top + 0.45)))                     # turned-down sheet
    for j in range(1, 4):                                                          # quilt stitching
        y = top + 0.45 + j * (d - 0.08 - top - 0.45) / 4
        p.append(line((0.3, y), (w - 0.3, y), style="thin"))
    fold = min(1.3, w * 0.28)
    p.append(("poly", [(w - 0.08, top), (w - 0.08 - fold, top), (w - 0.08, top + fold)], "light"))
    return p


def side_table(w, d):
    r = min(w, d) * 0.27
    return [rrect(0, 0, w, d, 0.1, "fill"), ellipse(w / 2, d / 2, r, r, "white"),
            ellipse(w / 2, d / 2, r * 0.35, r * 0.35, "thin", n=12, closed=False)]


def wardrobe(w, d):
    p: list[Prim] = [rect(0, 0, w, d, "light"), line((0, d - 0.1), (w, d - 0.1), style="thin")]
    n = max(1, round(w / 2.0))
    pw = w / n
    for i in range(n):
        x0, x1 = i * pw, (i + 1) * pw
        if i:
            p.append(line((x0, 0), (x0, d)))
        p.append(line((x0 + pw * 0.28, d * 0.74), (x0 + pw * 0.5, d * 0.3), (x1 - pw * 0.28, d * 0.74)))  # hangers
        p.append(line((x1 - 0.12 if i % 2 == 0 else x0 + 0.12, d - 0.35), (x1 - 0.12 if i % 2 == 0 else x0 + 0.12,
                                                                         d - 0.2), style="line"))         # handle
    return p


def dressing_table(w, d):
    c = min(1.3, w * 0.4)
    return [rect(0, 0, w, d * 0.5, "fill"), ellipse(w / 2, d * 0.12, w * 0.32, 0.08, "water", n=16),
            ellipse(w / 2, d - c / 2, c / 2, c / 2, "light", n=20)]


# ---------------------------------------------------------------------------------------------- living
def sofa(w, d):
    arm = min(0.55, w * 0.14)
    p: list[Prim] = [rrect(0, 0, w, d, 0.3, "fill"), rrect(arm, 0.1, w - arm, d * 0.34, 0.15, "dark")]
    n = max(1, round((w - 2 * arm) / 2.1))
    cw = (w - 2 * arm) / n
    for i in range(n):
        x = arm + i * cw
        p.append(rrect(x + 0.06, d * 0.36, x + cw - 0.06, d - 0.1, 0.22, "light"))
        p.append(rrect(x + 0.2, d * 0.12, x + cw - 0.2, d * 0.3, 0.1, "soft"))        # back cushion
    return p


def armchair(w, d):
    return sofa(w, d)


def coffee_table(w, d):
    return [rrect(0, 0, w, d, 0.2, "light"), rrect(w * 0.14, d * 0.16, w * 0.86, d * 0.84, 0.15, "fill")]


def rug(w, d):
    return [rrect(0, 0, w, d, 0.1, "rug"), rrect(0.25, 0.25, w - 0.25, d - 0.25, 0.08, "thin")]


def sofa_set(w, d):
    """3-seater against the back, armchairs at both ends facing in, coffee table on a rug."""
    sd = min(3.0, max(2.3, d * 0.3))
    a = min(2.8, max(2.0, w * 0.26))
    sl = max(3.0, w - 2 * a - 0.6)
    p = [rrect(a * 0.55, sd * 0.6, w - a * 0.55, min(d, sd + 0.9 + max(1.2, (d - sd) * 0.45) + 0.8), 0.1, "rug")]
    p += _sub(sofa(sl, sd), (w - sl) / 2, 0, sl, sd, 0)
    ay = min(sd + 0.4, max(0.0, d - a))
    p += _sub(armchair(a, a), 0, ay, a, a, 270)
    p += _sub(armchair(a, a), w - a, ay, a, a, 90)
    tw, td = max(1.5, sl * 0.55), max(1.2, min(2.4, (d - sd) * 0.45))
    p += _sub(coffee_table(tw, td), w / 2 - tw / 2, sd + 0.9, tw, td, 0)
    return p


def tv_unit(w, d):
    return [rect(0, 0, w, d, "fill"), rrect(w * 0.2, d * 0.18, w * 0.8, d * 0.42, 0.05, "dark")]


def shoe_rack(w, d):
    p: list[Prim] = [rect(0, 0, w, d, "light")]
    for i in range(1, 4):
        p.append(line((w * i / 4, 0.1), (w * i / 4, d - 0.1), style="thin"))
    return p


def chair(w, d):
    return [rrect(0, 0, w, d, min(w, d) * 0.35, "light"), line((w * 0.15, d * 0.2), (w * 0.85, d * 0.2))]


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
    p.append(rrect(tx0, ty0, tx1, ty1, 0.08, "fill"))
    p.append(rrect(tx0 + 0.25, ty0 + 0.25, tx1 - 0.25, ty1 - 0.25, 0.06, "thin"))
    return p


def round_dining(w, d):
    r = min(w, d) / 2
    c = min(1.4, r * 0.55)
    p: list[Prim] = []
    for a in (0, 90, 180, 270):
        cx = w / 2 + (r - c / 2) * math.cos(math.radians(a))
        cy = d / 2 + (r - c / 2) * math.sin(math.radians(a))
        rot = {0: 90, 90: 180, 180: 270, 270: 0}[a]
        p += _sub(chair(c, c), cx - c / 2, cy - c / 2, c, c, rot)
    p.append(ellipse(w / 2, d / 2, r - c * 0.85, r - c * 0.85, "fill"))
    return p


def desk(w, d):
    c = min(1.5, w * 0.4)
    return ([rect(0, 0, w, d * 0.55, "fill"), ellipse(w * 0.82, d * 0.14, 0.22, 0.22, "white", n=14)]
            + _sub(chair(c, c), w / 2 - c / 2, d - c, c, c, 180))


# ---------------------------------------------------------------------------------------------- wet areas
def wc(w, d):
    return [rrect(0.08, 0, w - 0.08, d * 0.3, 0.1, "white"),
            ellipse(w / 2, d * 0.62, w * 0.42, d * 0.36, "white"),
            ellipse(w / 2, d * 0.65, w * 0.27, d * 0.24, "thin", closed=False),
            ellipse(w / 2, d * 0.15, 0.07, 0.07, "line", n=10, closed=False)]


def basin(w, d):
    return [rrect(0, 0, w, d, 0.1, "light"), ellipse(w / 2, d * 0.56, w * 0.33, d * 0.3, "white"),
            ellipse(w / 2, d * 0.58, 0.06, 0.06, "thin", n=10, closed=False),
            line((w / 2, 0.08), (w / 2, d * 0.28), style="line")]


def vanity(w, d):
    p: list[Prim] = [rect(0, 0, w, d, "light")]
    n = 2 if w >= 3.6 else 1
    for i in range(n):
        cx = w * (i + 0.5) / n
        p.append(ellipse(cx, d * 0.56, min(0.75, w / n * 0.33), d * 0.3, "white"))
        p.append(line((cx, 0.08), (cx, d * 0.26)))
    return p


def shower(w, d):
    p: list[Prim] = [rect(0, 0, w, d, "white"), rect(0.12, 0.12, w - 0.12, d - 0.12, "thin")]
    p.append(line((0, d), (w, 0), style="line"))
    cx, cy = w * 0.5, d * 0.5
    p.append(rect(cx - 0.18, cy - 0.18, cx + 0.18, cy + 0.18, "light"))                   # drain grate
    for i in range(1, 3):
        p.append(line((cx - 0.18 + 0.12 * i, cy - 0.15), (cx - 0.18 + 0.12 * i, cy + 0.15), style="thin"))
    p.append(line((0.1, d - 0.05), (w - 0.1, d - 0.05), style="line"))                    # glass
    return p


def bathtub(w, d):
    return [rrect(0, 0, w, d, 0.3, "white"), rrect(0.25, 0.25, w - 0.25, d - 0.25, min(w, d) * 0.3, "water"),
            ellipse(w * 0.85, d / 2, 0.08, 0.08, "line", n=10, closed=False)]


def washing_machine(w, d):
    r = min(w, d) * 0.3
    return [rrect(0, 0, w, d, 0.15, "white"), ellipse(w / 2, d * 0.56, r, r, "water"),
            ellipse(w / 2, d * 0.56, r * 0.55, r * 0.55, "thin", n=16, closed=False),
            line((w * 0.15, d * 0.13), (w * 0.45, d * 0.13), style="thin"),
            ellipse(w * 0.8, d * 0.13, 0.07, 0.07, "line", n=8, closed=False)]


# ---------------------------------------------------------------------------------------------- kitchen
def counter(w, d):
    return [rect(0, 0, w, d, "light"), line((0, d - 0.1), (w, d - 0.1), style="thin")]


def sink(w, d):
    p: list[Prim] = [rrect(0, 0.15, w, d - 0.1, 0.1, "white")]
    bw = w * 0.5
    p.append(rrect(0.15, 0.35, bw - 0.05, d - 0.3, 0.15, "water"))
    p.append(ellipse((0.15 + bw - 0.05) / 2, (0.35 + d - 0.3) / 2, 0.07, 0.07, "line", n=10, closed=False))
    p.append(line(((0.15 + bw - 0.05) / 2, 0.2), ((0.15 + bw - 0.05) / 2, 0.42), style="line"))        # tap
    for i in range(5):                                                                        # drain board ribs
        x = bw + 0.2 + i * (w - bw - 0.4) / 4
        p.append(line((x, 0.4), (x, d - 0.35), style="thin"))
    return p


def hob(w, d):
    p: list[Prim] = [rrect(0, 0.1, w, d - 0.1, 0.1, "dark")]
    r = min(w, d) * 0.15
    for fx in (0.28, 0.72):
        for fy in (0.32, 0.64):
            p.append(ellipse(w * fx, d * fy, r, r, "white", n=18))
            p.append(ellipse(w * fx, d * fy, r * 0.45, r * 0.45, "thin", n=12, closed=False))
    for fx in (0.2, 0.4, 0.6, 0.8):                                                          # knobs
        p.append(ellipse(w * fx, d - 0.22, 0.06, 0.06, "light", n=8))
    return p


def fridge(w, d):
    return [rrect(0, 0, w, d, 0.1, "white"), line((w * 0.5, 0.05), (w * 0.5, d - 0.05), style="thin"),
            line((w * 0.42, d - 0.3), (w * 0.42, d - 0.12)), line((w * 0.58, d - 0.3), (w * 0.58, d - 0.12))]


# ---------------------------------------------------------------------------------------------- outdoor
def plant(w, d):
    r = min(w, d) / 2
    p: list[Prim] = [ellipse(w / 2, d / 2, r * 0.55, r * 0.55, "pot", n=20)]
    for i in range(6):
        a = 2 * math.pi * i / 6
        p.append(_leaf(w / 2 + math.cos(a) * r * 0.5, d / 2 + math.sin(a) * r * 0.5, r * 0.5, r * 0.22, a, "plant"))
    p.append(ellipse(w / 2, d / 2, r * 0.22, r * 0.22, "plant2", n=12))
    return p


def plant_tall(w, d):
    r = min(w, d) / 2
    p: list[Prim] = [ellipse(w / 2, d / 2, r * 0.45, r * 0.45, "pot", n=20)]
    for i in range(9):
        a = 2 * math.pi * i / 9 + 0.3
        p.append(_leaf(w / 2 + math.cos(a) * r * 0.55, d / 2 + math.sin(a) * r * 0.55, r * 0.48, r * 0.14, a,
                       "plant2" if i % 2 else "plant"))
    return p


def _leaf(cx, cy, rx, ry, a, style, n=14) -> Prim:
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
    return ("poly", pts, style)


ICONS: dict[str, Callable[..., list[Prim]]] = {
    "bed": bed, "side_table": side_table, "wardrobe": wardrobe, "dressing_table": dressing_table,
    "sofa": sofa, "armchair": armchair, "coffee_table": coffee_table, "rug": rug, "sofa_set": sofa_set,
    "tv_unit": tv_unit, "shoe_rack": shoe_rack, "chair": chair, "dining_set": dining_set,
    "round_dining": round_dining, "desk": desk, "wc": wc, "basin": basin, "vanity": vanity, "shower": shower,
    "bathtub": bathtub, "washing_machine": washing_machine, "counter": counter, "sink": sink, "hob": hob,
    "fridge": fridge, "plant": plant, "plant_tall": plant_tall,
}

# category, CAD layer, default size (w along the wall, d away from it, feet), rooms it belongs in
META: dict[str, dict] = {
    "bed": {"category": "bedroom", "layer": "A-FURN", "size": (5.0, 6.75), "rooms": ["bedroom", "servant"]},
    "side_table": {"category": "bedroom", "layer": "A-FURN", "size": (1.5, 1.5), "rooms": ["bedroom", "living"]},
    "wardrobe": {"category": "bedroom", "layer": "A-FURN", "size": (6.0, 2.0), "rooms": ["bedroom", "servant"]},
    "dressing_table": {"category": "bedroom", "layer": "A-FURN", "size": (3.0, 2.6), "rooms": ["bedroom"]},
    "sofa": {"category": "living", "layer": "A-FURN", "size": (6.5, 2.8), "rooms": ["living"]},
    "armchair": {"category": "living", "layer": "A-FURN", "size": (2.6, 2.6), "rooms": ["living"]},
    "coffee_table": {"category": "living", "layer": "A-FURN", "size": (3.0, 1.8), "rooms": ["living"]},
    "rug": {"category": "living", "layer": "A-FURN", "size": (6.0, 4.0), "rooms": ["living", "bedroom"]},
    "sofa_set": {"category": "living", "layer": "A-FURN", "size": (10.0, 8.0), "rooms": ["living"]},
    "tv_unit": {"category": "living", "layer": "A-FURN", "size": (5.0, 1.3), "rooms": ["living", "bedroom"]},
    "shoe_rack": {"category": "living", "layer": "A-FURN", "size": (3.0, 1.2), "rooms": ["foyer"]},
    "chair": {"category": "dining", "layer": "A-FURN", "size": (1.5, 1.5), "rooms": ["dining"]},
    "dining_set": {"category": "dining", "layer": "A-FURN", "size": (6.0, 5.0), "rooms": ["dining"]},
    "round_dining": {"category": "dining", "layer": "A-FURN", "size": (4.5, 4.5), "rooms": ["dining"]},
    "desk": {"category": "study", "layer": "A-FURN", "size": (3.5, 3.2), "rooms": ["study", "bedroom"]},
    "wc": {"category": "bath", "layer": "P-FIXT", "size": (1.5, 2.3), "rooms": ["toilet"]},
    "basin": {"category": "bath", "layer": "P-FIXT", "size": (2.0, 1.6), "rooms": ["toilet"]},
    "vanity": {"category": "bath", "layer": "P-FIXT", "size": (3.5, 1.8), "rooms": ["toilet"]},
    "shower": {"category": "bath", "layer": "P-FIXT", "size": (3.0, 3.0), "rooms": ["toilet"]},
    "bathtub": {"category": "bath", "layer": "P-FIXT", "size": (5.0, 2.5), "rooms": ["toilet"]},
    "washing_machine": {"category": "utility", "layer": "P-FIXT", "size": (2.0, 2.0), "rooms": ["utility"]},
    "counter": {"category": "kitchen", "layer": "A-FURN", "size": (6.0, 2.0), "rooms": ["kitchen"]},
    "sink": {"category": "kitchen", "layer": "P-FIXT", "size": (3.0, 1.8), "rooms": ["kitchen"]},
    "hob": {"category": "kitchen", "layer": "A-EQPM", "size": (2.0, 1.8), "rooms": ["kitchen"]},
    "fridge": {"category": "kitchen", "layer": "A-EQPM", "size": (2.5, 2.3), "rooms": ["kitchen"]},
    "plant": {"category": "outdoor", "layer": "L-PLNT", "size": (1.3, 1.3), "rooms": ["balcony"]},
    "plant_tall": {"category": "outdoor", "layer": "L-PLNT", "size": (1.6, 1.6), "rooms": ["balcony", "living"]},
}
DEFAULT_SIZE: dict[str, tuple[float, float]] = {k: v["size"] for k, v in META.items()}


# Standard sizes (feet; w along the wall, d away from it): beds by Indian mattress sizes (single 36 in,
# single+ 42 in, double 54 in, queen 60 in, king 72 in; lengths 75 / 78 / 81 in), sanitary ware and joinery
# by common catalogue / NKBA-guide sizes. A detected item snaps to the nearest standard size (if within
# 30 %), so a bed drawn with its bedspread still reads as a real bed.
STANDARD: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "bed": ((3.0, 3.5, 4.5, 5.0, 6.0), (6.25, 6.5, 6.75)),
    "side_table": ((1.25, 1.5, 1.75), (1.25, 1.5, 1.75)),
    "wardrobe": ((), (2.0,)),
    "wc": ((1.25, 1.5, 1.75), (2.0, 2.25, 2.5)),
    "basin": ((1.5, 1.75, 2.0, 2.5), (1.25, 1.5, 1.75)),
    "counter": ((), (2.0,)),
    "sofa": ((), (2.75, 3.0)),
    "washing_machine": ((2.0,), (2.0,)),
    "fridge": ((2.0, 2.5, 3.0), (2.25, 2.5)),
    "tv_unit": ((), (1.25, 1.5)),
}


# The largest real item of a kind (feet, w along the wall x d): an outline that also takes in a rug, a
# bedspread or the floor around it is cut back to it (an 8-seat table with chairs is about 9 x 6.5 ft).
MAX_SIZE: dict[str, tuple[float, float]] = {
    "dining_set": (8.0, 6.5), "round_dining": (6.5, 6.5), "sofa_set": (12.0, 10.0), "bed": (6.5, 7.0),
    "side_table": (2.25, 2.25), "wc": (2.0, 2.75), "basin": (3.0, 2.0), "hob": (3.0, 2.0), "sink": (4.0, 2.0),
    "coffee_table": (4.5, 3.0), "armchair": (3.0, 3.0), "washing_machine": (2.25, 2.25),
}


def standard_size(icon: str, w_ft: float, d_ft: float, tol: float = 0.3) -> tuple[float, float]:
    """Nearest standard (w, d) for an icon; a dimension with no standard (or too far from all) is kept."""
    ws, ds = STANDARD.get(icon, ((), ()))

    def snap(v, opts):
        if not opts or v <= 0:
            return v
        best = min(opts, key=lambda o: abs(o - v))
        return best if abs(best - v) <= tol * best else v
    w, d = snap(w_ft, ws), snap(d_ft, ds)
    mw, md = MAX_SIZE.get(icon, (0.0, 0.0))
    return (min(w, mw) if mw else w), (min(d, md) if md else d)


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
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}">',
           f'<title>{icon} ({META[icon]["category"]})</title>']
    for kind, pts, st in shapes(icon, w, d, params):
        fill, stroke, sw = STYLES[st]
        p = " ".join(f"{x * scale + 4:.1f},{y * scale + 4:.1f}" for x, y in pts)
        f = "#%02X%02X%02X" % fill if (kind == "poly" and fill) else "none"
        s = ' stroke="#%02X%02X%02X" stroke-width="%.1f" stroke-linejoin="round"' % (*stroke, sw) if stroke else ""
        tag = "polygon" if kind == "poly" else "polyline"
        out.append(f'<{tag} points="{p}" fill="{f}"{s}/>')
    out.append("</svg>")
    return "\n".join(out)
