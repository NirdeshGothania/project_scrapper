"""
S8 Furniture and fixtures, "icons" mode: furniture found in the original, redrawn from the icon library.

1. Solid blobs per room: furniture ink (floor patterns removed) is closed, and holes are filled -
   also holes closed by a wall (a U-shaped counter against a wall), but never the room itself.
2. Each blob gets the type of the room it sits in - in an open-plan region, of the nearest label
   (FOYER / LIVING / DINING share one region).
3. Size in FEET (plan scale from S10) + which wall it backs onto decide the icon and its rotation:
   bedroom -> bed (+ side tables), wardrobe;  living -> sofa set / sofa / armchair / TV unit;
   dining -> dining set from the chairs;  toilet -> shower, WC, basin;  kitchen -> counters along the
   walls with ink, sink, hob (circle cluster);  utility -> washing machine;  balcony -> a plant (decor).
Nothing is placed without evidence in the original, except the optional balcony plant.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .fixtures import remove_patterns
from .scene import Fixture

ROT = {"top": 0, "right": 90, "bottom": 180, "left": 270}


@dataclass
class Blob:
    x0: float
    y0: float
    x1: float
    y1: float
    area: float              # px^2 at 1x
    fill: float
    kind: str = ""           # room type of the blob

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2


def room_type(label: str) -> str:
    s = (label or "").upper()
    for key, words in (("toilet", ("TOI", "TOILET", "BATH", "WC", "POWDER")),
                       ("bedroom", ("BED", "BEDROOM", "GUEST", "KIDS")),
                       ("kitchen", ("KITCHEN", "KIT", "PANTRY")),
                       ("dining", ("DINING",)), ("living", ("LIVING", "DRAWING", "FAMILY", "LOUNGE", "HALL")),
                       ("foyer", ("FOYER", "LOBBY", "ENTRANCE", "ENTRY", "PASSAGE")),
                       ("utility", ("UTILITY", "WASH", "SERVICE")), ("study", ("STUDY", "OFFICE")),
                       ("servant", ("SERVANT", "MAID", "SERV")), ("balcony", ("BALCONY", "BAL", "DECK", "TERRACE"))):
        if any(w in s for w in words):
            return key
    return "other"


# ---------------------------------------------------------------------------------------------- blobs
def solid_blobs(ink: np.ndarray, m: np.ndarray, k: float, prof: dict, min_px: float) -> tuple[list[Blob], np.ndarray]:
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return [], np.zeros_like(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    P = 3                                                    # pad with "outside": the wall ring must be closed
    mm = np.pad(m[y0:y1, x0:x1], P)
    sub = np.pad((ink[y0:y1, x0:x1] & m[y0:y1, x0:x1]).astype(np.uint8), P)
    sub = remove_patterns(sub, prof)
    # an edge parallel to the floor stripes comes out dashed after pattern removal: bridge dashes along
    # each axis (line kernels) for the rectangle finder; hole filling uses a gentler closing so
    # neighbouring items (dining chairs) stay apart
    L = int(3 * k) | 1
    bridged = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    bridged = cv2.morphologyEx(bridged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    rects = find_rectangles(bridged, k, ppf_hint=_ppf_hint(), min_ft=1.2, max_ft=9.0)
    closed = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * k) | 1,) * 2))
    ring = (cv2.dilate(1 - mm, np.ones((3, 3), np.uint8)) & mm) | (1 - mm)
    base = (closed | ring).astype(np.uint8)
    holes = (ndi.binary_fill_holes(base).astype(np.uint8) & (1 - base)) & mm
    nh, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    keep = np.zeros(nh, np.uint8)
    keep[1:] = hs[1:, cv2.CC_STAT_AREA] < 0.35 * mm.sum()             # never the room itself
    filled = ((closed | keep[hl]) & mm).astype(np.uint8)[P:-P, P:-P]
    mm = mm[P:-P, P:-P]
    solid = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.5 * k) | 1,) * 2))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    out = []
    full = np.zeros_like(m)
    full[y0:y1, x0:x1] = solid
    for i in range(1, n):
        bx, by, bw, bh, a = st[i]
        if a / (k * k) < min_px:
            continue
        out.append(Blob((bx + x0) / k, (by + y0) / k, (bx + bw + x0) / k, (by + bh + y0) / k, a / (k * k),
                        a / float(bw * bh)))
    # outline rectangles (bed, wardrobe, table ...) found even where the outline isn't pixel-closed;
    # a rectangle replaces the blobs it covers when it is the more complete reading
    for rx0, ry0, rx1, ry1 in rects:
        rb = Blob((rx0 - P + x0) / k, (ry0 - P + y0) / k, (rx1 - P + x0) / k, (ry1 - P + y0) / k,
                  (rx1 - rx0) * (ry1 - ry0) / (k * k), 1.0)
        if rb.area < min_px:
            continue
        inside = [b for b in out if b.x0 >= rb.x0 - 2 and b.y0 >= rb.y0 - 2 and b.x1 <= rb.x1 + 2 and b.y1 <= rb.y1 + 2]
        if any(_iou(b, rb) > 0.6 for b in out) and not inside:
            continue
        out = [b for b in out if b not in inside]
        out.append(rb)
        full[int(rb.y0 * k):int(rb.y1 * k), int(rb.x0 * k):int(rb.x1 * k)] |= m[int(rb.y0 * k):int(rb.y1 * k),
                                                                              int(rb.x0 * k):int(rb.x1 * k)]
    return out, full


_PPF = threading.local()             # px/ft of the plan being furnished, per worker thread


def _ppf_hint() -> float:
    return getattr(_PPF, "v", 10.0)


def _iou(a: Blob, b: Blob) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    u = a.w * a.h + b.w * b.h - inter
    return inter / u if u > 0 else 0.0


def find_rectangles(outline: np.ndarray, k: float, ppf_hint: float, min_ft: float, max_ft: float,
                    min_cov: float = 0.6) -> list[tuple[int, int, int, int]]:
    """Axis-aligned rectangles drawn as outlines: pairs of long parallel segments whose connecting edges
    are mostly inked (>= min_cov, so dashed edges count). Returns (x0, y0, x1, y1) in mask pixels,
    larger / better-covered first, non-overlapping."""
    L = max(5, int(min_ft * ppf_hint * k))
    Lmax = int(max_ft * ppf_hint * k)
    dil = cv2.dilate(outline, np.ones((3, 3), np.uint8))
    found = []
    for vertical in (True, False):
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, L) if vertical else (L, 1))
        segs_m = cv2.morphologyEx(outline, cv2.MORPH_OPEN, kern)
        n, _, st, _ = cv2.connectedComponentsWithStats(segs_m, connectivity=8)
        raw = []
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            raw.append((x + w / 2, y, y + h) if vertical else (y + h / 2, x, x + w))
        # collinear pieces of one edge (interrupted by pillows, a door, a label) become one segment when
        # together they cover >= 35 % of its span
        raw.sort()
        segs, used = [], [False] * len(raw)
        for i, a in enumerate(raw):
            if used[i]:
                continue
            grp = [a]
            for j in range(i + 1, len(raw)):
                if not used[j] and abs(raw[j][0] - a[0]) <= 1.5 * k:
                    grp.append(raw[j])
                    used[j] = True
            s0, s1 = min(g[1] for g in grp), max(g[2] for g in grp)
            covered = sum(g[2] - g[1] for g in grp)
            segs += [g for g in grp]
            if len(grp) > 1 and covered >= 0.35 * (s1 - s0):
                segs.append((float(np.mean([g[0] for g in grp])), s0, s1))
        segs.sort()
        for i, a in enumerate(segs):
            for b in segs[i + 1:]:
                gap = b[0] - a[0]
                if gap < L:
                    continue
                if gap > Lmax:
                    break
                s0, s1 = max(a[1], b[1]), min(a[2], b[2])
                if s1 - s0 < max(L, 0.7 * min(a[2] - a[1], b[2] - b[1])):
                    continue
                c0, c1 = int(a[0]), int(b[0]) + 1

                def edge_cov(pos):
                    best = 0.0
                    for p in range(int(pos) - 3, int(pos) + 4):
                        if vertical and 0 <= p < dil.shape[0]:
                            best = max(best, float(dil[p, c0:c1].mean()))
                        elif not vertical and 0 <= p < dil.shape[1]:
                            best = max(best, float(dil[c0:c1, p].mean()))
                    return best
                # one connecting edge must be clearly drawn; the other may be mostly lost (an edge
                # parallel to the floor stripes is removed with them, or pillows cover it)
                ca, cb = edge_cov(s0), edge_cov(s1 - 1)
                cov = (max(ca, cb) + min(ca, cb)) / 2
                if max(ca, cb) >= min_cov and min(ca, cb) >= 0.3:
                    r = (c0, int(s0), c1, int(s1)) if vertical else (int(s0), c0, int(s1), c1)
                    found.append((cov, (r[2] - r[0]) * (r[3] - r[1]), r))
    found.sort(key=lambda f: (-round(f[0], 1), -f[1]))
    out: list[tuple[int, int, int, int]] = []
    for _, _, r in found:
        ok = True
        for o in out:
            ix = max(0, min(r[2], o[2]) - max(r[0], o[0]))
            iy = max(0, min(r[3], o[3]) - max(r[1], o[1]))
            if ix * iy > 0.3 * min((r[2] - r[0]) * (r[3] - r[1]), (o[2] - o[0]) * (o[3] - o[1])):
                ok = False
                break
        if ok:
            out.append(r)
    return out


def _gap(mask: np.ndarray, k: float, x0, y0, x1, y1, side: str, limit_px: float) -> float:
    """Free distance (1x px) from a box edge to the nearest wall on one side. `mask` = 1 where free
    (not wall / window), so small enclosed niches inside a room don't count as walls."""
    H, W = mask.shape
    lim = int(limit_px * k)
    if side in ("top", "bottom"):
        xs = slice(max(0, int(x0 * k)), min(W, int(x1 * k)))
        rng = range(int(y0 * k) - 1, max(-1, int(y0 * k) - lim), -1) if side == "top" else \
            range(int(y1 * k), min(H, int(y1 * k) + lim))
        for i, y in enumerate(rng):
            if mask[y, xs].mean() < 0.5:
                return i / k
    else:
        ys = slice(max(0, int(y0 * k)), min(H, int(y1 * k)))
        rng = range(int(x0 * k) - 1, max(-1, int(x0 * k) - lim), -1) if side == "left" else \
            range(int(x1 * k), min(W, int(x1 * k) + lim))
        for i, x in enumerate(rng):
            if mask[ys, x].mean() < 0.5:
                return i / k
    return limit_px


_TL = threading.local()            # per-thread free-space mask (plans run in a thread pool)


def wall_side(b: Blob, mask: np.ndarray, k: float, ppf: float) -> tuple[str, float]:
    free = getattr(_TL, "free", None)
    free = mask if free is None else free
    gaps = {s: _gap(free, k, b.x0, b.y0, b.x1, b.y1, s, 12 * ppf) for s in ("top", "bottom", "left", "right")}
    s = min(gaps, key=gaps.get)
    return s, gaps[s]


def _along(b: Blob, side: str) -> tuple[float, float]:
    """(size along the wall, size away from it) in px."""
    return (b.w, b.h) if side in ("top", "bottom") else (b.h, b.w)


def _fx(room_id, icon, cx, cy, w, d, side, **params) -> Fixture:
    return Fixture(room_id=room_id, outline=[], icon=icon, cx=round(cx, 2), cy=round(cy, 2), w=round(w, 2),
                   d=round(d, 2), rot=ROT[side], params=params)


def _anchor(b: Blob, side: str, w: float, d: float) -> tuple[float, float]:
    """Centre of a w x d item whose back sits on the blob's wall-side edge, centred across it."""
    if side == "top":
        return b.cx, b.y0 + d / 2
    if side == "bottom":
        return b.cx, b.y1 - d / 2
    if side == "left":
        return b.x0 + d / 2, b.cy
    return b.x1 - d / 2, b.cy


# ---------------------------------------------------------------------------------------------- rules
def furnish(rooms, roommap, texts, ink: np.ndarray, gray1x: np.ndarray, door_zone: np.ndarray, k: float,
            ppf: float, prof: dict, decor: bool = True, barrier: np.ndarray | None = None
            ) -> tuple[list[Fixture], np.ndarray]:
    label_of = {t.id: t for t in texts}
    _TL.free = (1 - barrier).astype(np.uint8) if barrier is not None else None
    _TL.ink = ink
    _PPF.v = ppf
    out: list[Fixture] = []
    used = np.zeros_like(ink)
    sq = ppf * ppf
    m_all = (roommap.labels > 0).astype(np.uint8)
    kinds_of = {r.id: {room_type(label_of[t].label) for t in r.text_ids if t in label_of and label_of[t].label}
                for r in rooms}
    for r in rooms:
        labels = [label_of[t] for t in r.text_ids if t in label_of and label_of[t].label]
        kinds = [room_type(t.label) for t in labels]
        m = roommap.mask(r.id)
        if r.kind == "outdoor" or "balcony" in kinds:
            if decor:
                out += _balcony_plant(r, m, k, ppf)
            continue
        if r.kind == "closet" and r.area_px <= 6.0 * sq:
            # a small closed box beside the sofa / bed is a drawn side table
            xs = [p[0] for p in r.polygon]
            ys = [p[1] for p in r.polygon]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            cx_, cy_ = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            near = {roommap.at(px, py) for px, py in ((min(xs) - 6, cy_), (max(xs) + 6, cy_), (cx_, min(ys) - 6),
                                                       (cx_, max(ys) + 6))} - {None, r.id}
            living_side = any(kinds_of.get(n, set()) & {"living", "bedroom", "dining", "foyer", "servant"}
                              for n in near)
            against_wall = wall_side(Blob(min(xs), min(ys), max(xs), max(ys), 0, 1), m_all, k, ppf)[1] <= 0.6 * ppf
            if living_side and against_wall and w >= 0.9 * ppf and h >= 0.9 * ppf and max(w, h) <= 2.6 * ppf:
                out.append(_fx(r.id, "side_table", (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                               w * 0.9, h * 0.9, "top"))
            continue
        if r.kind in ("closet", "shaft", "passage") or not labels:
            continue
        blobs, solid = solid_blobs(ink & (1 - door_zone), m, k, prof, min_px=0.8 * sq)
        used |= solid
        for b in blobs:                                              # nearest label decides the type
            t = min(labels, key=lambda t: math.hypot(b.cx - (t.label_box[0] + t.label_box[2]) / 2,
                                                     b.cy - (t.label_box[1] + t.label_box[3]) / 2))
            b.kind = room_type(t.label)
        for kind in sorted(set(kinds)):
            mine = [b for b in blobs if b.kind == kind]
            fn = RULES.get(kind)
            if fn:
                out += fn(r, mine, m, k, ppf)
        if "kitchen" in kinds:
            out += _kitchen(r, [b for b in blobs if b.kind == "kitchen"], m, ink, gray1x, k, ppf)
        if r.kind == "service" or "utility" in kinds:
            out += _utility(r, blobs, m, k, ppf)
    return _suppress(out), used


# counters sit under sinks / hobs by design; everything else must not overlap another item
_STACKS = {("counter", "sink"), ("counter", "hob"), ("sink", "counter"), ("hob", "counter"),
           ("side_table", "sofa_set"), ("sofa_set", "side_table")}     # a sofa set's box is loose


def _box(f: Fixture):
    w, d = (f.w, f.d) if f.rot in (0, 180) else (f.d, f.w)
    return f.cx - w / 2, f.cy - d / 2, f.cx + w / 2, f.cy + d / 2


def _suppress(fixtures: list[Fixture]) -> list[Fixture]:
    out: list[Fixture] = []
    for f in fixtures:
        a = _box(f)
        clash = False
        for g in out:
            if (f.icon, g.icon) in _STACKS:
                continue
            b = _box(g)
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if small > 0 and ix * iy > 0.35 * small:
                clash = True
                break
        if not clash:
            out.append(f)
    return out


def _bedroom(r, blobs, m, k, ppf):
    out = []
    ft = lambda v: v / ppf  # noqa: E731
    beds = [b for b in blobs if min(ft(b.w), ft(b.h)) >= 3.3 and b.area / ppf ** 2 >= 16]
    if beds:
        b = max(beds, key=lambda b: b.area)
        side = _head_side(b, m, k, ppf)
        across, along = _along(b, side)
        bw = min(across, 5.8 * ppf) if ft(across) >= 4.2 else min(across, 3.6 * ppf)
        bl = min(max(along, 6.0 * ppf), 7.0 * ppf)
        # the drawn outline is often the bedspread without the pillows: keep the FOOT on the far edge
        # and let the head extend over the pillow area
        far = {"top": (b.cx, b.y1 - bl / 2), "bottom": (b.cx, b.y0 + bl / 2),
               "left": (b.x1 - bl / 2, b.cy), "right": (b.x0 + bl / 2, b.cy)}
        cx, cy = far[side] if along < bl else _anchor(b, side, bw, bl)
        out.append(_fx(r.id, "bed", cx, cy, bw, bl, side))
        st = 1.5 * ppf                                               # side tables beside the head
        hx = {"top": cy - bl / 2, "bottom": cy + bl / 2, "left": cx - bl / 2, "right": cx + bl / 2}[side]
        for s_ in (-1, 1):
            off = (bw / 2 + st / 2 + 0.2 * ppf) * s_
            if side in ("top", "bottom"):
                tx, ty = cx + off, hx + (st / 2 if side == "top" else -st / 2)
            else:
                tx, ty = hx + (st / 2 if side == "left" else -st / 2), cy + off
            if _inside(m, k, tx - st / 2, ty - st / 2, tx + st / 2, ty + st / 2):
                out.append(_fx(r.id, "side_table", tx, ty, st, st, side))
        blobs = [x for x in blobs if x is not b]
    out += _wardrobes(r, blobs, m, k, ppf)
    return out


def _head_side(b: Blob, m, k, ppf) -> str:
    """Which side the bed head is on.
    1. geometry: a bed is at most ~7.5 ft long, so the head can only be on a side whose perpendicular
       extent is a plausible bed length (the outline often includes a wide bedspread);
    2. among those, the side with the most pillow / headboard ink in a strip outside the bed;
    3. else the nearest wall."""
    sides = ["top", "bottom", "left", "right"]
    plausible = [s for s in sides if (_along(b, s)[1] / ppf) <= 7.5]
    if len(plausible) in (1, 2) and len({_along(b, s)[1] for s in plausible}) == 1 and len(plausible) < 4:
        cands = plausible
    else:
        cands = sides
    ink = getattr(_TL, "ink", None)
    if ink is None:
        ws = wall_side(b, m, k, ppf)[0]
        return ws if ws in cands else cands[0]
    s = 2.5 * ppf                                          # pillows may sit beyond the drawn mattress
    strips = {"top": (b.x0, b.y0 - s, b.x1, b.y0 + 0.3 * ppf), "bottom": (b.x0, b.y1 - 0.3 * ppf, b.x1, b.y1 + s),
              "left": (b.x0 - s, b.y0, b.x0 + 0.3 * ppf, b.y1), "right": (b.x1 - 0.3 * ppf, b.y0, b.x1 + s, b.y1)}
    H, W = ink.shape
    dens = {}
    for side in cands:
        x0, y0, x1, y1 = strips[side]
        a, c = max(0, int(y0 * k)), max(0, int(x0 * k))
        bb, d = min(H, int(y1 * k)), min(W, int(x1 * k))
        dens[side] = float(ink[a:bb, c:d].mean()) if bb > a and d > c else 0.0
    best = max(dens, key=dens.get)
    others = sorted(dens.values())[-2] if len(dens) > 1 else 0.0
    if dens[best] >= 0.04 and (len(dens) == 1 or dens[best] >= 1.2 * others):
        return best
    ws = wall_side(b, m, k, ppf)[0]
    return ws if ws in cands else best


def _wardrobes(r, blobs, m, k, ppf):
    out = []
    for b in blobs:
        side, gap = wall_side(b, m, k, ppf)
        along, depth = _along(b, side)
        if 1.2 * ppf <= depth <= 2.8 * ppf and along >= 3.5 * ppf and along >= 1.6 * depth and gap <= 0.9 * ppf:
            cx, cy = _anchor(b, side, along, depth)
            out.append(_fx(r.id, "wardrobe", cx, cy, along, depth, side))
    return out


def _living(r, blobs, m, k, ppf):
    out = []
    for b in sorted(blobs, key=lambda b: -b.area):
        side, gap = wall_side(b, m, k, ppf)
        along, depth = _along(b, side)
        a_ft, d_ft = along / ppf, depth / ppf
        cx, cy = _anchor(b, side, along, depth)
        if a_ft >= 5 and d_ft >= 4.5 and b.area / ppf ** 2 >= 20:
            out.append(_fx(r.id, "sofa_set", cx, cy, along, depth, side))
        elif a_ft >= 4.5 and 2.0 <= d_ft <= 3.6:
            out.append(_fx(r.id, "sofa", cx, cy, along, depth, side))
        elif 2.0 <= a_ft <= 3.4 and 2.0 <= d_ft <= 3.4:
            out.append(_fx(r.id, "armchair", cx, cy, along, depth, side))
        elif a_ft >= 3 and 0.8 <= d_ft < 2.0 and gap <= 0.8 * ppf:
            out.append(_fx(r.id, "tv_unit", cx, cy, along, depth, side))
    return out


def _dining(r, blobs, m, k, ppf):
    chairs = [b for b in blobs if 1.0 * ppf <= b.w <= 2.3 * ppf and 1.0 * ppf <= b.h <= 2.3 * ppf]
    if len(chairs) < 2:
        return []
    x0 = min(b.x0 for b in chairs)
    y0 = min(b.y0 for b in chairs)
    x1 = max(b.x1 for b in chairs)
    y1 = max(b.y1 for b in chairs)
    w, h = x1 - x0, y1 - y0
    if w < 3 * ppf or h < 3 * ppf:
        return []
    horizontal = w >= h
    long_ft = (w if horizontal else h) / ppf
    seats = 6 if long_ft >= 5.5 or len(chairs) >= 5 else 4
    along, depth = (w, h) if horizontal else (h, w)
    return [_fx(r.id, "dining_set", (x0 + x1) / 2, (y0 + y1) / 2, along, depth, "top" if horizontal else "left",
                seats=seats)]


def _toilet(r, blobs, m, k, ppf):
    out = []
    rest = list(blobs)
    room_area = float(m.sum()) / (k * k)
    showers = [b for b in rest if b.area / ppf ** 2 >= 6 and min(b.w, b.h) >= 2.2 * ppf
               and b.area <= 0.38 * room_area and max(b.w, b.h) <= 4.2 * ppf]                  # a shower never fills the toilet
    if showers:
        b = max(showers, key=lambda b: b.area)
        side, _ = wall_side(b, m, k, ppf)
        along, depth = _along(b, side)
        out.append(_fx(r.id, "shower", b.cx, b.cy, along, depth, side))
        rest.remove(b)
    for b in rest:
        side, _ = wall_side(b, m, k, ppf)
        along, depth = _along(b, side)
        a, d = along / ppf, depth / ppf
        if not (0.9 <= a <= 3.2 and 0.9 <= d <= 3.2):
            continue
        if d >= 1.15 * a:                                            # deeper than wide: WC
            w_, d_ = min(max(a, 1.3), 1.8) * ppf, min(max(d, 2.0), 2.5) * ppf
            cx, cy = _anchor(b, side, w_, d_)
            out.append(_fx(r.id, "wc", cx, cy, w_, d_, side))
        else:
            cx, cy = _anchor(b, side, along, depth)
            out.append(_fx(r.id, "basin", cx, cy, along, depth, side))
    # every toilet has one WC: with two basin-like items and no WC, the deeper / larger one is the WC
    basins = [f for f in out if f.icon == "basin"]
    if len(basins) >= 2 and not any(f.icon == "wc" for f in out):
        f = max(basins, key=lambda f: (f.d / max(f.w, 1e-6), f.w * f.d))
        f.icon, f.w, f.d = "wc", min(max(f.w, 1.3 * ppf), 1.8 * ppf), min(max(f.d, 2.1 * ppf), 2.5 * ppf)
    return out


def _kitchen(r, blobs, m, ink, gray1x, k, ppf):
    """Counters: 2 ft bands along walls that carry furniture ink. Sink: a blob in a band. Hob: a cluster
    of 3+ small circles (HoughCircles)."""
    out = []
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return out
    X0, X1, Y0, Y1 = xs.min() / k, (xs.max() + 1) / k, ys.min() / k, (ys.max() + 1) / k
    depth = 2.0 * ppf
    bands = {"top": (X0, Y0, X1, Y0 + depth), "bottom": (X0, Y1 - depth, X1, Y1),
             "left": (X0, Y0, X0 + depth, Y1), "right": (X1 - depth, Y0, X1, Y1)}
    placed = []
    for side, (bx0, by0, bx1, by1) in bands.items():
        sl = (slice(int(by0 * k), int(by1 * k)), slice(int(bx0 * k), int(bx1 * k)))
        band_ink, band_m = ink[sl] & m[sl], m[sl]
        if band_m.sum() == 0 or band_ink.sum() / band_m.sum() < 0.06:
            continue
        axis = 0 if side in ("top", "bottom") else 1
        prof = band_ink.any(axis=axis)
        idx = np.flatnonzero(cv2.dilate(prof.astype(np.uint8).reshape(-1, 1), np.ones((int(1.5 * ppf * k) | 1, 1),
                                                                                       np.uint8)).ravel())
        if idx.size == 0:
            continue
        a0, a1 = idx.min() / k, (idx.max() + 1) / k
        if (a1 - a0) < 3 * ppf:
            continue
        if side in ("top", "bottom"):
            c = (bx0 + a0 + bx0 + a1) / 2, (by0 + by1) / 2
            w_ = a1 - a0
        else:
            c = (bx0 + bx1) / 2, (by0 + a0 + by0 + a1) / 2
            w_ = a1 - a0
        out.append(_fx(r.id, "counter", c[0], c[1], w_, depth, side))
        placed.append((side, bands[side], a0, a1))
    if not placed:
        return out
    # hob: cluster of small circles inside a counter band
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray1x, (3, 3), 0), cv2.HOUGH_GRADIENT, 1.2, max(3, int(0.6 * ppf)),
                               param1=80, param2=10, minRadius=max(2, int(0.2 * ppf)), maxRadius=int(0.55 * ppf))
    hob_at = None
    if circles is not None:
        pts = [(x, y) for x, y, _ in circles[0] if m[min(m.shape[0] - 1, int(y * k)), min(m.shape[1] - 1, int(x * k))]]
        best = []
        for p in pts:
            near = [q for q in pts if math.hypot(q[0] - p[0], q[1] - p[1]) <= 1.6 * ppf]
            if len(near) > len(best):
                best = near
        if len(best) >= 3:
            hob_at = (float(np.mean([q[0] for q in best])), float(np.mean([q[1] for q in best])))
    for side, (bx0, by0, bx1, by1), a0, a1 in placed:
        if hob_at and bx0 - 0.3 * ppf <= hob_at[0] <= bx1 + 0.3 * ppf and by0 - 0.3 * ppf <= hob_at[1] <= by1 + 0.3 * ppf:
            cx, cy = ((hob_at[0], (by0 + by1) / 2) if side in ("top", "bottom") else ((bx0 + bx1) / 2, hob_at[1]))
            out.append(_fx(r.id, "hob", cx, cy, 2.0 * ppf, 1.8 * ppf, side))
            hob_at = None
    # sink: the most elongated blob lying in a counter band
    for b in blobs:
        for side, (bx0, by0, bx1, by1), a0, a1 in placed:
            if bx0 - 0.5 * ppf <= b.cx <= bx1 + 0.5 * ppf and by0 - 0.5 * ppf <= b.cy <= by1 + 0.5 * ppf:
                along, _ = _along(b, side)
                if 1.3 * ppf <= along <= 4.0 * ppf:
                    cx, cy = ((b.cx, (by0 + by1) / 2) if side in ("top", "bottom") else ((bx0 + bx1) / 2, b.cy))
                    out.append(_fx(r.id, "sink", cx, cy, max(2.6 * ppf, along), 1.8 * ppf, side))
                    return out
    return out


def _utility(r, blobs, m, k, ppf):
    for b in blobs:
        if 1.6 * ppf <= b.w <= 3.0 * ppf and 1.6 * ppf <= b.h <= 3.0 * ppf:
            side, _ = wall_side(b, m, k, ppf)
            s = 2.0 * ppf
            cx, cy = _anchor(b, side, s, s)
            return [_fx(r.id, "washing_machine", cx, cy, s, s, side)]
    return []


def _balcony_plant(r, m, k, ppf):
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return []
    s = 1.3 * ppf
    x0, x1, y0, y1 = xs.min() / k, (xs.max() + 1) / k, ys.min() / k, (ys.max() + 1) / k
    if min(x1 - x0, y1 - y0) < 2.0 * ppf:
        return []
    cands = [(x0 + s * 0.75, y0 + s * 0.75), (x1 - s * 0.75, y0 + s * 0.75), (x0 + s * 0.75, y1 - s * 0.75),
             (x1 - s * 0.75, y1 - s * 0.75)]
    for cx, cy in cands:
        if _inside(m, k, cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2):
            return [_fx(r.id, "plant", cx, cy, s, s, "top")]
    return []


def _inside(m, k, x0, y0, x1, y1) -> bool:
    H, W = m.shape
    a, b, c, d = int(y0 * k), int(y1 * k), int(x0 * k), int(x1 * k)
    if a < 0 or c < 0 or b > H or d > W or b <= a or d <= c:
        return False
    return m[a:b, c:d].mean() > 0.97


RULES = {"bedroom": _bedroom, "servant": _bedroom, "living": _living, "dining": _dining, "toilet": _toilet,
         "study": _wardrobes}
