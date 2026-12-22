"""
3D furniture and sanitary ware: one parametric model per 2D icon (homish_enrich/cv/icons.py).

Every model is built in the icon's own frame, in FEET:
    u in [0, w]  along the wall it backs onto      (world X before rotation)
    v in [0, d]  away from that wall (v = 0 = back) (world Z before rotation)
    h            height above the room's floor      (world Y)
so the fixture's centre, size and rotation from scene.json (the same numbers the 2D icon is drawn with)
place it in 3D without any new detection. Heights follow common catalogue / ergonomic sizes: bed top
22-24 in, seat 16-18 in, counter 34-36 in, wardrobe 7 ft, WC 15 in pan / 30 in cistern, basin 32-34 in.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .mesh import FT, ROT, MeshBuilder, plan_rotation, scale, translate


class F:
    """Model helper in the icon frame (feet): box(u0, v0, u1, v1, h0, h1)."""

    def __init__(self, b: MeshBuilder):
        self.b = b

    def box(self, u0, v0, u1, v1, h0, h1, mat, top=None):
        self.b.box(u0, u1, h0, h1, v0, v1, mat, top=top)

    def cyl(self, cu, cv, ru, rv, h0, h1, mat, n=20, top=None):
        self.b.cylinder(cu, cv, ru, rv, h0, h1, mat, n=n, top=top)

    def rod(self, p0, p1, r, mat, n=12):
        """p = (u, h, v)."""
        self.b.cylinder_axis(p0, p1, r, mat, n=n)

    def ball(self, cu, ch, cv, ru, rh, rv, mat, n=12, m=7, floor=None):
        self.b.sphere((cu, ch, cv), ru, rh, rv, mat, n=n, m=m, y_min=floor)

    def legs(self, u0, v0, u1, v1, h1, mat="black", s=0.15):
        for u, v in ((u0, v0), (u1 - s, v0), (u0, v1 - s), (u1 - s, v1 - s)):
            self.box(u, v, u + s, v + s, 0, h1, mat)

    def sub(self, fn, u0, v0, w, d, rot, *args):
        """A child model drawn in its own w x d frame, placed at (u0, v0) and rotated like icons._sub."""
        a = {0: (1, 0, 0, 1, 0, 0), 180: (-1, 0, 0, -1, w, d), 90: (0, -1, 1, 0, d, 0), 270: (0, 1, -1, 0, 0, w)}[rot]
        with self.b.frame(plan_rotation(a[0], a[1], a[2], a[3], a[4] + u0, a[5] + v0)):
            fn(self, w, d, *args)


# ---------------------------------------------------------------------------------------------- bedroom
def bed(f: F, w, d):
    hb = min(0.35, d * 0.06)
    f.box(0, 0, w, hb, 0, 3.4, "fabric_dark")                                      # headboard
    f.box(0.3, hb + 0.3, w - 0.3, d - 0.3, 0, 0.3, "black")                          # plinth
    f.box(0.05, hb, w - 0.05, d, 0.3, 1.05, "wood")                                  # frame
    f.box(0.12, hb + 0.05, w - 0.12, d - 0.08, 1.05, 1.75, "linen")                  # mattress
    n = 2 if w >= 4.2 else 1
    pw = (w - 0.6 - 0.3 * (n - 1)) / n
    for i in range(n):
        x = 0.3 + i * (pw + 0.3)
        f.box(x, hb + 0.2, x + pw, hb + 1.3, 1.75, 2.12, "linen")                     # pillows
    f.box(0.08, hb + 1.85, w - 0.08, d - 0.04, 1.75, 1.88, "blanket")                 # bedspread
    f.box(0.08, d - 0.08, w - 0.08, d - 0.02, 1.15, 1.88, "blanket")                  # its fold over the foot


def side_table(f: F, w, d):
    f.box(0.05, 0.05, w - 0.05, d - 0.05, 0, 1.75, "wood")
    r = min(w, d)
    f.cyl(w / 2, d / 2, r * 0.13, r * 0.13, 1.75, 2.35, "steel", n=12)               # lamp stem
    f.cyl(w / 2, d / 2, r * 0.3, r * 0.3, 2.3, 2.85, "linen", n=18)                   # shade


def wardrobe(f: F, w, d):
    f.box(0, 0, w, d - 0.06, 0, 7.0, "wood_light")
    n = max(1, round(w / 2.0))
    pw = w / n
    for i in range(n):
        x0, x1 = i * pw, (i + 1) * pw
        f.box(x0 + 0.02, d - 0.06, x1 - 0.02, d, 0.15, 6.9, "wood_light")             # door panels
        hx = x1 - 0.2 if i % 2 == 0 else x0 + 0.2
        f.box(hx - 0.03, d, hx + 0.03, d + 0.05, 3.0, 4.2, "steel")                    # handle


def dressing_table(f: F, w, d):
    f.box(0, 0, w, d * 0.5, 0, 2.5, "wood")
    f.box(w * 0.2, 0, w * 0.8, 0.08, 2.5, 5.2, "steel")                               # mirror
    c = min(1.3, w * 0.4)
    f.cyl(w / 2, d - c / 2, c * 0.4, c * 0.4, 0, 1.5, "fabric", n=16)                  # stool


# ---------------------------------------------------------------------------------------------- living
def sofa(f: F, w, d):
    arm = min(0.55, w * 0.14)
    back = d * 0.3
    f.legs(0.05, 0.05, w - 0.05, d - 0.05, 0.3)
    f.box(0, 0, w, d, 0.3, 1.3, "fabric")                                              # base
    f.box(0, 0, w, back, 1.3, 2.75, "fabric")                                          # back
    f.box(0, back, arm, d, 1.3, 2.1, "fabric")                                         # arms
    f.box(w - arm, back, w, d, 1.3, 2.1, "fabric")
    n = max(1, round((w - 2 * arm) / 2.1))
    cw = (w - 2 * arm) / n
    for i in range(n):
        x = arm + i * cw
        f.box(x + 0.03, back, x + cw - 0.03, d - 0.05, 1.3, 1.65, "cushion")           # seat cushions
        f.box(x + 0.1, back, x + cw - 0.1, back + 0.45, 1.65, 2.55, "cushion")         # back cushions


def armchair(f: F, w, d):
    sofa(f, w, d)


def coffee_table(f: F, w, d):
    f.legs(0.1, 0.1, w - 0.1, d - 0.1, 1.25, "wood", 0.14)
    f.box(0, 0, w, d, 1.25, 1.4, "wood")


def rug(f: F, w, d):
    f.box(0, 0, w, d, 0, 0.03, "rug")


def sofa_set(f: F, w, d):
    """Same layout as the 2D icon: 3-seater on the back, armchairs facing in, coffee table on a rug."""
    sd = min(3.0, max(2.3, d * 0.3))
    a = min(2.8, max(2.0, w * 0.26))
    sl = max(3.0, w - 2 * a - 0.6)
    rx0, rx1 = a * 0.55, w - a * 0.55
    ry0, ry1 = sd * 0.6, min(d, sd + 0.9 + max(1.2, (d - sd) * 0.45) + 0.8)
    f.box(rx0, ry0, rx1, ry1, 0, 0.03, "rug")
    f.sub(sofa, (w - sl) / 2, 0, sl, sd, 0)
    ay = min(sd + 0.4, max(0.0, d - a))
    f.sub(armchair, 0, ay, a, a, 270)
    f.sub(armchair, w - a, ay, a, a, 90)
    tw, td = max(1.5, sl * 0.55), max(1.2, min(2.4, (d - sd) * 0.45))
    f.sub(coffee_table, w / 2 - tw / 2, sd + 0.9, tw, td, 0)


def tv_unit(f: F, w, d):
    f.box(0, 0, w, d, 0, 1.6, "wood")
    f.box(w * 0.12, 0.05, w * 0.88, 0.2, 2.7, 2.7 + w * 0.76 * 0.5625, "screen")       # 16:9 panel on the wall


def shoe_rack(f: F, w, d):
    f.box(0, 0, w, d, 0, 3.0, "wood_light")


def chair(f: F, w, d):
    f.legs(0.12, 0.12, w - 0.12, d - 0.1, 1.45, "wood", 0.12)
    f.box(0.08, 0.1, w - 0.08, d - 0.08, 1.45, 1.62, "fabric")
    f.box(0.12, 0.0, w - 0.12, 0.14, 1.62, 3.0, "wood")


def dining_set(f: F, w, d, seats: int = 6):
    c = min(1.6, max(1.1, d * 0.22))
    n = max(1, seats // 2)
    tx0, tx1, ty0, ty1 = c * 0.5, w - c * 0.5, c * 0.85, d - c * 0.85
    span = (tx1 - tx0) / n
    for i in range(n):
        cx = tx0 + span * (i + 0.5)
        f.sub(chair, cx - c / 2, 0, c, c, 0)
        f.sub(chair, cx - c / 2, d - c, c, c, 180)
    f.legs(tx0 + 0.15, ty0 + 0.15, tx1 - 0.15, ty1 - 0.15, 2.38, "wood", 0.18)
    f.box(tx0, ty0, tx1, ty1, 2.38, 2.55, "wood")


def round_dining(f: F, w, d):
    r = min(w, d) / 2
    c = min(1.4, r * 0.55)
    for a in (0, 90, 180, 270):
        cx = w / 2 + (r - c / 2) * math.cos(math.radians(a))
        cy = d / 2 + (r - c / 2) * math.sin(math.radians(a))
        f.sub(chair, cx - c / 2, cy - c / 2, c, c, {0: 90, 90: 180, 180: 270, 270: 0}[a])
    tr = r - c * 0.85
    f.cyl(w / 2, d / 2, 0.25, 0.25, 0, 2.38, "wood", n=14)
    f.cyl(w / 2, d / 2, tr, tr, 2.38, 2.55, "wood", n=28)


def desk(f: F, w, d):
    dd = d * 0.55
    f.box(0, 0, 0.12, dd, 0, 2.35, "wood")
    f.box(w - 0.12, 0, w, dd, 0, 2.35, "wood")
    f.box(0, 0, w, dd, 2.35, 2.5, "wood")
    f.box(w * 0.7, 0.1, w * 0.95, 0.3, 2.5, 3.3, "black")                              # lamp
    c = min(1.5, w * 0.4)
    f.sub(chair, w / 2 - c / 2, d - c, c, c, 180)


# ---------------------------------------------------------------------------------------------- wet areas
def wc(f: F, w, d):
    f.box(0.12, 0, w - 0.12, d * 0.3, 0, 2.5, "ceramic")                              # cistern
    f.box(0.18, d * 0.3 - 0.02, w - 0.18, d * 0.3 + 0.1, 1.3, 1.36, "ceramic")
    f.cyl(w / 2, d * 0.6, w * 0.28, d * 0.28, 0, 1.0, "ceramic", n=20)                  # pedestal
    f.cyl(w / 2, d * 0.62, w * 0.42, d * 0.36, 1.0, 1.32, "ceramic", n=24)              # bowl + seat
    f.cyl(w / 2, d * 0.15, 0.07, 0.07, 2.5, 2.56, "steel", n=10)                       # flush button


def basin(f: F, w, d):
    f.box(0, 0, w, d, 1.0, 2.6, "cabinet")                                            # wall-hung vanity
    f.box(-0.02, -0.0, w + 0.02, d + 0.03, 2.6, 2.75, "ceramic")
    f.cyl(w / 2, d * 0.56, w * 0.33, d * 0.3, 2.75, 2.77, "water", n=24)                 # bowl
    f.cyl(w / 2, 0.18, 0.05, 0.05, 2.75, 3.15, "steel", n=10)                          # tap
    f.box(w / 2 - 0.04, 0.18, w / 2 + 0.04, 0.45, 3.08, 3.15, "steel")
    f.box(w * 0.12, 0, w * 0.88, 0.05, 3.6, 5.6, "steel")                               # mirror


def vanity(f: F, w, d):
    f.box(0, 0, w, d, 0.3, 2.6, "cabinet")
    f.box(0, 0, w, d + 0.03, 2.6, 2.75, "ceramic")
    n = 2 if w >= 3.6 else 1
    for i in range(n):
        cx = w * (i + 0.5) / n
        f.cyl(cx, d * 0.56, min(0.75, w / n * 0.33), d * 0.3, 2.75, 2.77, "water", n=24)
        f.cyl(cx, 0.18, 0.05, 0.05, 2.75, 3.15, "steel", n=10)
    f.box(w * 0.08, 0, w * 0.92, 0.05, 3.6, 5.6, "steel")


def shower(f: F, w, d):
    f.box(0, 0, w, d, 0, 0.08, "ceramic")                                             # tray
    f.box(w / 2 - 0.2, d / 2 - 0.2, w / 2 + 0.2, d / 2 + 0.2, 0.08, 0.09, "steel_dark")   # drain
    f.box(0, d - 0.04, w, d, 0.08, 6.5, "glass")                                       # glass screen
    f.box(0, d - 0.06, 0.06, d + 0.02, 0.08, 6.5, "steel")
    f.rod((w / 2, 4.0, 0.06), (w / 2, 6.6, 0.06), 0.04, "steel")
    f.rod((w / 2, 6.6, 0.06), (w / 2, 6.6, 0.6), 0.04, "steel")
    f.cyl(w / 2, 0.6, 0.28, 0.28, 6.5, 6.58, "steel", n=16)                             # rain head


def bathtub(f: F, w, d):
    t = 0.25
    f.box(0, 0, w, t, 0, 1.8, "ceramic")
    f.box(0, d - t, w, d, 0, 1.8, "ceramic")
    f.box(0, t, t, d - t, 0, 1.8, "ceramic")
    f.box(w - t, t, w, d - t, 0, 1.8, "ceramic")
    f.box(t, t, w - t, d - t, 0, 1.35, "water")
    f.cyl(w * 0.85, d / 2, 0.06, 0.06, 1.8, 2.2, "steel", n=10)


def washing_machine(f: F, w, d):
    f.box(0, 0, w, d, 0, 2.8, "ceramic")
    f.box(0.05, d * 0.05, w - 0.05, d * 0.25, 2.8, 2.82, "steel")                      # control panel
    r = min(w, 2.8) * 0.3
    f.rod((w / 2, 1.3, d), (w / 2, 1.3, d + 0.06), r, "steel_dark", n=20)              # door ring
    f.rod((w / 2, 1.3, d + 0.06), (w / 2, 1.3, d + 0.08), r * 0.72, "black", n=20)      # glass


# ---------------------------------------------------------------------------------------------- kitchen
def _base_cabinet(f: F, w, d, top="granite"):
    f.box(0, 0, w, d - 0.08, 0.3, 2.75, "cabinet")
    f.box(0.05, 0, w - 0.05, d - 0.2, 0, 0.3, "black")                                # toe kick
    f.box(0, 0, w, d, 2.75, 2.95, top)


def counter(f: F, w, d):
    _base_cabinet(f, w, d)


def sink(f: F, w, d):
    _base_cabinet(f, w, d)
    bw = w * 0.5
    f.box(0.15, 0.3, bw - 0.05, d - 0.25, 2.95, 2.97, "steel")                          # rim
    f.box(0.25, 0.4, bw - 0.15, d - 0.35, 2.97, 2.975, "steel_dark")                     # bowl (read as recessed)
    f.box(bw + 0.1, 0.3, w - 0.15, d - 0.25, 2.95, 2.97, "steel")                        # drain board
    for i in range(5):
        x = bw + 0.25 + i * (w - bw - 0.55) / 4
        f.box(x - 0.015, 0.4, x + 0.015, d - 0.35, 2.97, 2.98, "steel_dark")
    tx = (0.15 + bw - 0.05) / 2
    f.cyl(tx, 0.2, 0.06, 0.06, 2.95, 3.75, "steel", n=10)                              # tap
    f.rod((tx, 3.7, 0.2), (tx, 3.7, 0.75), 0.045, "steel", n=10)


def hob(f: F, w, d):
    _base_cabinet(f, w, d)
    f.box(0.1, 0.15, w - 0.1, d - 0.15, 2.95, 2.99, "black")
    r = min(w, d) * 0.13
    for fx in (0.28, 0.72):
        for fy in (0.33, 0.66):
            f.cyl(w * fx, d * fy, r, r, 2.99, 3.04, "steel_dark", n=16)
            f.cyl(w * fx, d * fy, r * 0.45, r * 0.45, 3.04, 3.07, "black", n=12)


def fridge(f: F, w, d):
    f.box(0, 0, w, d - 0.05, 0, 6.2, "steel")
    f.box(0.02, d - 0.05, w / 2 - 0.01, d, 0.1, 6.15, "steel")
    f.box(w / 2 + 0.01, d - 0.05, w - 0.02, d, 0.1, 6.15, "steel")
    for x in (w / 2 - 0.12, w / 2 + 0.08):
        f.box(x, d, x + 0.04, d + 0.06, 3.0, 4.6, "steel_dark")


# ---------------------------------------------------------------------------------------------- outdoor
def plant(f: F, w, d):
    r = min(w, d) / 2
    f.cyl(w / 2, d / 2, r * 0.5, r * 0.5, 0, 1.1, "pot", n=18)
    f.ball(w / 2, 1.75, d / 2, r * 0.95, 0.85, r * 0.95, "plant", floor=1.05)
    f.ball(w / 2 + r * 0.25, 2.2, d / 2 - r * 0.2, r * 0.55, 0.55, r * 0.55, "plant_dark")


def plant_tall(f: F, w, d):
    r = min(w, d) / 2
    f.cyl(w / 2, d / 2, r * 0.45, r * 0.45, 0, 1.4, "pot", n=18)
    f.cyl(w / 2, d / 2, 0.07, 0.07, 1.4, 3.0, "wood", n=8)
    f.ball(w / 2, 3.6, d / 2, r * 0.9, 1.3, r * 0.9, "plant", n=14, m=8)
    f.ball(w / 2 - r * 0.2, 4.4, d / 2 + r * 0.1, r * 0.55, 0.7, r * 0.55, "plant_dark")


MODELS: dict[str, Callable] = {
    "bed": bed, "side_table": side_table, "wardrobe": wardrobe, "dressing_table": dressing_table,
    "sofa": sofa, "armchair": armchair, "coffee_table": coffee_table, "rug": rug, "sofa_set": sofa_set,
    "tv_unit": tv_unit, "shoe_rack": shoe_rack, "chair": chair, "dining_set": dining_set,
    "round_dining": round_dining, "desk": desk, "wc": wc, "basin": basin, "vanity": vanity, "shower": shower,
    "bathtub": bathtub, "washing_machine": washing_machine, "counter": counter, "sink": sink, "hob": hob,
    "fridge": fridge, "plant": plant, "plant_tall": plant_tall,
}


def build_icon(b: MeshBuilder, icon: str, w_ft: float, d_ft: float, params: dict | None = None):
    """Model `icon` (w_ft along the wall, d_ft away from it) in the icon frame: origin at the back-left
    corner, feet. The caller's frame maps it to the world."""
    fn = MODELS[icon]
    f = F(b)
    if icon == "dining_set":
        fn(f, w_ft, d_ft, int((params or {}).get("seats", 6)))
    else:
        fn(f, w_ft, d_ft)


def place_matrix(cx_m: float, cz_m: float, floor_y: float, w_ft: float, d_ft: float, rot: int) -> np.ndarray:
    """Icon frame (feet, back-left corner) -> world: centre the footprint, rotate like icons.place, metres."""
    a = ROT.get(int(rot) % 360, ROT[0])
    return (translate(cx_m, floor_y, cz_m) @ plan_rotation(*a) @ scale(FT)
            @ translate(-w_ft / 2, 0.0, -d_ft / 2))
