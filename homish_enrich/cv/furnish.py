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
            ppf: float, prof: dict, decor: bool = True, barrier: np.ndarray | None = None,
            templates: list | None = None, openings: list | None = None,
            expected_bedrooms: int | None = None) -> tuple[list[Fixture], np.ndarray]:
    label_of = {t.id: t for t in texts}
    _TL.free = (1 - barrier).astype(np.uint8) if barrier is not None else None
    _TL.ink = ink
    _PPF.v = ppf
    used = np.zeros_like(ink)
    sq = ppf * ppf
    m_all = (roommap.labels > 0).astype(np.uint8)
    kinds_of = {r.id: {room_type(label_of[t].label) for t in r.text_ids if t in label_of and label_of[t].label}
                for r in rooms}
    parent = _inherit_wet_kinds(rooms, roommap, kinds_of, ppf)
    _unread_bedrooms(rooms, kinds_of, ppf, expected_bedrooms)
    # 1. the builder's own symbols, found by template matching, come first: exact place and orientation
    # read text only: an unread blob the OCR stage kept (a hob's burners read as "8 8") is no label
    text_boxes = [b for t in texts for b, v in ((t.label_box, t.label), (t.dim_box, t.dim)) if b and v]
    out: list[Fixture] = template_fixtures(rooms, roommap, kinds_of, gray1x, templates or [], ppf, text_boxes,
                                           parent)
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
            mine_t = [f for f in out if f.room_id == r.id and (f.params or {}).get("source") == "template"]
            have = {f.icon for f in mine_t}
            # a sink or hob found by its symbol stands on a counter along the wall it backs onto
            anchors = {SIDE_OF_ROT[f.rot] for f in mine_t if f.icon in ("sink", "hob")}
            out += [f for f in _kitchen(r, [b for b in blobs if b.kind == "kitchen"], m, ink, gray1x, k, ppf,
                                        anchors=anchors)
                    if f.icon not in have]                     # the builder's own symbol wins
        if r.kind == "service" or "utility" in kinds:
            out += _utility(r, blobs, m, k, ppf)
    out = _suppress(_prefer_templates(out))
    # 2. a bedroom whose bed was neither matched nor traced still gets one, planned by the rules
    for r in rooms:
        kinds = kinds_of.get(r.id, set())
        if r.kind in ("closet", "shaft", "passage", "outdoor") or not ({"bedroom", "servant"} & kinds):
            continue
        if any(f.room_id == r.id and f.icon == "bed" for f in out):
            continue
        labels = " ".join(label_of[t].label or "" for t in r.text_ids if t in label_of)
        master = any(w in labels.upper() for w in ("MASTER", "M BED", "M.BED", "MBED", "M. BED"))
        out += plan_bed(r, roommap.mask(r.id), k, ppf, door_zone, openings or (),
                        [f for f in out if f.room_id == r.id], master=master)
    return _bedside_only(out, ppf), used


def _bedside_only(fixtures: list[Fixture], ppf: float) -> list[Fixture]:
    """In a room with a bed, a side table stands beside the bed's head (within ~1.5 ft of the head
    corners); others are stray symbol matches and go."""
    beds = {f.room_id: f for f in fixtures if f.icon == "bed"}
    out = []
    for f in fixtures:
        b = beds.get(f.room_id)
        if f.icon != "side_table" or b is None:
            out.append(f)
            continue
        x0, y0, x1, y1 = _box(b)
        side = {0: "top", 180: "bottom", 270: "left", 90: "right"}.get(b.rot, "top")
        if side in ("top", "bottom"):
            hy = y0 if side == "top" else y1
            corners = [(x0, hy), (x1, hy)]
        else:
            hx = x0 if side == "left" else x1
            corners = [(hx, y0), (hx, y1)]
        tx0, ty0, tx1, ty1 = _box(f)
        reach = 1.5 * ppf
        if any(tx0 - reach <= cx <= tx1 + reach and ty0 - reach <= cy <= ty1 + reach for cx, cy in corners):
            out.append(f)
    return out


def _unread_bedrooms(rooms, kinds_of, ppf, expected: int | None) -> None:
    """The listing says how many bedrooms the unit has. When fewer bedroom labels were read (a spaced
    "M.BED ROOM" the OCR lost, a label that only kept its dimension), the largest unlabelled rooms of
    bedroom size are the missing bedrooms: 90-260 sq ft, at least 8.5 ft across, nearly rectangular,
    and not the biggest space of the plan (the living / dining)."""
    if not expected or ppf <= 0:
        return
    have = sum(1 for r in rooms if "bedroom" in kinds_of.get(r.id, set()))
    missing = int(expected) - have
    if missing <= 0:
        return
    from .scale import poly_box, rect_fill
    sq = ppf * ppf
    real = [r for r in rooms if r.kind not in ("closet", "shaft", "outdoor", "drop", "service")]
    biggest = max((r.area_px for r in real), default=0)
    cands = []
    for r in real:
        if kinds_of.get(r.id) or r.area_px >= biggest:
            continue
        x0, y0, x1, y1 = poly_box(r.polygon)
        if not (90 <= r.area_px / sq <= 260) or min(x1 - x0, y1 - y0) < 8.5 * ppf or rect_fill(r.polygon) < 0.75:
            continue
        cands.append(r)
    for r in sorted(cands, key=lambda r: -r.area_px)[:missing]:
        kinds_of[r.id] = {"bedroom"}


_WET = ("toilet", "kitchen", "utility")


def _inherit_wet_kinds(rooms, roommap, kinds_of, ppf) -> dict[str, str]:
    """A toilet is often split in two by a drawn line (the shower step, a vanity edge): the label lands in one
    half and the WC in the other, unlabelled one. An unlabelled region that touches a toilet / kitchen /
    utility across such a thin line (probes a few px past each side land in that room) is searched as part of
    it. Only small regions: a big unlabelled area is a real space of its own."""
    by_id = {r.id: r for r in rooms}
    parent: dict[str, str] = {}
    for r in rooms:
        # unlabelled halves, and closets: a counter strip drawn as a closed box beside the kitchen
        if r.kind not in ("unlabelled", "closet") or kinds_of.get(r.id) or r.area_px > 60 * ppf * ppf:
            continue
        xs = [p[0] for p in r.polygon]
        ys = [p[1] for p in r.polygon]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        off = max(4.0, 0.35 * ppf)                         # past a thin line, not past a wall
        votes: dict[str, int] = {}
        owners: dict[str, dict[str, int]] = {}
        for t in (0.25, 0.5, 0.75):
            px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            for qx, qy in ((x0 - off, py), (x1 + off, py), (px, y0 - off), (px, y1 + off)):
                n = roommap.at(qx, qy)
                if n and n != r.id and n in by_id:
                    for kd in kinds_of.get(n, ()):
                        if kd in _WET:
                            votes[kd] = votes.get(kd, 0) + 1
                            owners.setdefault(kd, {})[n] = owners.get(kd, {}).get(n, 0) + 1
        if votes:
            best = max(votes, key=votes.get)
            if votes[best] >= 2:                           # a shared edge, not a corner touch
                kinds_of[r.id] = {best}
                parent[r.id] = max(owners[best], key=owners[best].get)
    return parent


def boxes_of(regions: dict[str, list]) -> list:
    """The searched boxes in the order templates.match() indexes them."""
    return [b for bs in regions.values() for b in bs]


def _on_text(h, text_boxes, frac: float = 0.2) -> bool:
    """A hit whose box is covered by a room label / dimension is the label's letters, not a symbol."""
    area = max(1e-6, (h.x1 - h.x0) * (h.y1 - h.y0))
    for x0, y0, x1, y1 in text_boxes:
        ix = max(0.0, min(h.x1, x1) - max(h.x0, x0))
        iy = max(0.0, min(h.y1, y1) - max(h.y0, y0))
        if ix * iy > frac * area:
            return True
    return False


def template_fixtures(rooms, roommap, kinds_of, gray1x, templates, ppf, text_boxes=(),
                      parent: dict[str, str] | None = None) -> list[Fixture]:
    if not templates:
        return []
    from .templates import match
    regions: dict[str, list] = {}
    owner: dict[tuple, str] = {}
    for r in rooms:
        xs = [p[0] for p in r.polygon]
        ys = [p[1] for p in r.polygon]
        b = (min(xs), min(ys), max(xs), max(ys))
        for kd in kinds_of.get(r.id, ()):
            regions.setdefault(kd, []).append(b)
        owner[b] = r.id
    boxes = boxes_of(regions)
    # a bed outline may carry its room label inside; any other symbol on a label is the label's letters
    hits = [h for h in match(gray1x, regions, templates, ppf)
            if h.icon == "bed" or not _on_text(h, text_boxes)]
    # a room split in parts (a kitchen and its counter strip) is still one room: its caps hold across
    # the parts, the strongest hits kept
    parent = parent or {}
    limits: dict[str, int] = {}
    for t in templates:
        if t.max_per_room:
            limits[t.icon] = max(limits.get(t.icon, 0), t.max_per_room)
    seen: dict[tuple, int] = {}
    joint = []
    for h in sorted(hits, key=lambda h: -h.score):
        rid0 = owner.get(boxes[h.region]) if 0 <= h.region < len(boxes) else None
        key = (h.icon, parent.get(rid0, rid0))
        if limits.get(h.icon) and seen.get(key, 0) >= limits[h.icon]:
            continue
        seen[key] = seen.get(key, 0) + 1
        joint.append(h)
    out: list[Fixture] = []
    chairs: dict[str, list] = {}
    sets = set()
    for h in joint:
        # the labelled room it was searched in - not whatever closed shape lies under its centre
        # (a drawn table top is a closed outline of its own)
        rid = owner.get(boxes[h.region]) if 0 <= h.region < len(boxes) else roommap.at(h.cx, h.cy)
        if h.icon == "chair":
            chairs.setdefault(rid, []).append(h)
            continue
        params = {**h.params, "source": "template", "score": round(h.score, 3)}
        if h.icon == "dining_set":
            sets.add(rid)
            params.setdefault("seats", 6)
        out.append(_fx(rid, h.icon, h.cx, h.cy, h.along, h.depth, h.back, **params))
    for rid, cs in chairs.items():
        if rid in sets or len(cs) < 2:
            continue
        x0, y0 = min(c.x0 for c in cs), min(c.y0 for c in cs)
        x1, y1 = max(c.x1 for c in cs), max(c.y1 for c in cs)
        if min(x1 - x0, y1 - y0) < 2.5 * ppf:
            continue
        horizontal = (x1 - x0) >= (y1 - y0)
        seats = max(4, min(8, len(cs) + len(cs) % 2))
        along, depth = (x1 - x0, y1 - y0) if horizontal else (y1 - y0, x1 - x0)
        out.append(_fx(rid, "dining_set", (x0 + x1) / 2, (y0 + y1) / 2, along, depth, "top" if horizontal else "left",
                       seats=seats, source="template", score=round(float(np.mean([c.score for c in cs])), 3)))
    return out


# a guessed item of the same kind as one found by its symbol in the same room is a duplicate
_FAMILY = {"chair": "dining_set", "round_dining": "dining_set"}


def _prefer_templates(fixtures: list[Fixture]) -> list[Fixture]:
    found = {(f.room_id, _FAMILY.get(f.icon, f.icon)) for f in fixtures if (f.params or {}).get("source") == "template"}
    return [f for f in fixtures
            if (f.params or {}).get("source") == "template" or (f.room_id, _FAMILY.get(f.icon, f.icon)) not in found]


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
        out.append(_fx(r.id, "bed", cx, cy, bw, bl, side, group=f"bed-{r.id}"))
        st = 1.5 * ppf                                               # side tables beside the head
        hx = {"top": cy - bl / 2, "bottom": cy + bl / 2, "left": cx - bl / 2, "right": cx + bl / 2}[side]
        for s_ in (-1, 1):
            off = (bw / 2 + st / 2 + 0.2 * ppf) * s_
            if side in ("top", "bottom"):
                tx, ty = cx + off, hx + (st / 2 if side == "top" else -st / 2)
            else:
                tx, ty = hx + (st / 2 if side == "left" else -st / 2), cy + off
            if _inside(m, k, tx - st / 2, ty - st / 2, tx + st / 2, ty + st / 2):
                out.append(_fx(r.id, "side_table", tx, ty, st, st, side, group=f"bed-{r.id}"))
        blobs = [x for x in blobs if x is not b]
    out += _wardrobes(r, blobs, m, k, ppf)
    return out


def _head_side(b: Blob, m, k, ppf) -> str:
    """Which side the bed head stands on. A bed's head is against a WALL - that comes first:
    1. plausible: a bed is at most ~7.5 ft long, so the head is on a side whose perpendicular extent is a
       bed length (the outline often includes a wide bedspread);
    2. against a wall: of those, the sides with a wall within ~1.2 ft;
    3. pillows: among the remaining candidates, the side with the most pillow / headboard ink just
       outside or inside the head edge; else the nearest wall."""
    sides = ["top", "bottom", "left", "right"]
    plausible = [s_ for s_ in sides if _along(b, s_)[1] / ppf <= 7.5] or sides
    free = getattr(_TL, "free", None)
    mask = free if free is not None else m
    gaps = {s_: _gap(mask, k, b.x0, b.y0, b.x1, b.y1, s_, 3.0 * ppf) for s_ in sides}
    walled = [s_ for s_ in plausible if gaps[s_] <= 1.2 * ppf]
    cands = walled or plausible
    if len(cands) == 1:
        return cands[0]
    ink = getattr(_TL, "ink", None)
    if ink is not None:
        if free is not None and free.shape == ink.shape:
            ink = ink & free                               # pillows, not the wall behind them
        H, W = ink.shape

        def density(box):
            x0, y0, x1, y1 = box
            a, c = max(0, int(y0 * k)), max(0, int(x0 * k))
            bb, d = min(H, int(y1 * k)), min(W, int(x1 * k))
            return float(ink[a:bb, c:d].mean()) if bb > a and d > c else 0.0

        # pillows are drawn just inside the head edge: a band from ~2 in to ~1.2 ft in, clear of the
        # bed's own outline and of its side edges
        e, n = 0.18 * ppf, 1.2 * ppf
        sx, sy = 0.15 * (b.x1 - b.x0), 0.15 * (b.y1 - b.y0)
        bands = {"top": (b.x0 + sx, b.y0 + e, b.x1 - sx, b.y0 + n),
                 "bottom": (b.x0 + sx, b.y1 - n, b.x1 - sx, b.y1 - e),
                 "left": (b.x0 + e, b.y0 + sy, b.x0 + n, b.y1 - sy),
                 "right": (b.x1 - n, b.y0 + sy, b.x1 - e, b.y1 - sy)}
        # pillows differ from the bed's body: outlined pillows on a plain sheet, or light pillows on a
        # filled bedspread - the band that differs most from the body is the head
        cx_, cy_ = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        hw, hh = 0.2 * (b.x1 - b.x0), 0.2 * (b.y1 - b.y0)
        body = density((cx_ - hw, cy_ - hh, cx_ + hw, cy_ + hh))
        inside = {side: abs(density(bands[side]) - body) for side in cands}
        best = max(inside, key=inside.get)
        rest = sorted(inside.values())[-2]
        if inside[best] >= 0.02 and inside[best] >= 1.5 * rest:
            return best
        st = 2.5 * ppf
        strips = {"top": (b.x0, b.y0 - st, b.x1, b.y0 + 1.2 * ppf),
                  "bottom": (b.x0, b.y1 - 1.2 * ppf, b.x1, b.y1 + st),
                  "left": (b.x0 - st, b.y0, b.x0 + 1.2 * ppf, b.y1),
                  "right": (b.x1 - 1.2 * ppf, b.y0, b.x1 + st, b.y1)}
        dens = {side: density(strips[side]) for side in cands}
        best = max(dens, key=dens.get)
        others = sorted(dens.values())[-2]
        if dens[best] >= 0.04 and dens[best] >= 1.2 * others:
            return best
    return min(cands, key=lambda s_: gaps[s_])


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
        if a_ft >= 5 and d_ft >= 4.5 and b.area / ppf ** 2 >= 20 and not any(f.icon == "sofa_set" for f in out):
            out.append(_fx(r.id, "sofa_set", cx, cy, along, depth, side))      # one sofa set per living area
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


SIDE_OF_ROT = {v: k_ for k_, v in ROT.items()}


def _kitchen(r, blobs, m, ink, gray1x, k, ppf, anchors: set | None = None):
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
        need = 0.04 if side in (anchors or set()) else 0.10        # evidence-backed sides need less ink
        if band_m.sum() == 0 or band_ink.sum() / band_m.sum() < need:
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


# ------------------------------------------------------------------------------- planned bed (no symbol)
# Bed sizes (w x l, feet), largest first: king 72x78 in, queen 60x78, double 54x75, single+ 42x75, single 36x75
BED_SIZES = [(6.0, 6.5), (5.0, 6.5), (4.5, 6.25), (3.5, 6.25), (3.0, 6.25)]
# planning clearances (feet): a walkway beside the bed (24 in), at its foot (24 in min, 36 in comfortable),
# a side table (18 in)
SIDE_WALK, FOOT_MIN, FOOT_GOOD, SIDE_TABLE = 2.0, 2.0, 3.0, 1.5


def _shrink(b, e):
    return b[0] + e, b[1] + e, b[2] - e, b[3] - e


def plan_bed(r, m, k, ppf, door_zone, openings=(), placed=(), master: bool = False) -> list[Fixture]:
    """A bed for a bedroom whose own bed symbol was not found, placed as a designer would:
      * head against a solid wall - not the wall the door is in, preferably not under a window;
      * the largest standard bed that leaves a 2 ft walkway beside it (one side may be the wall for a
        single) and 2-3 ft at its foot; a master bedroom may take a king;
      * centred on its wall, slid along it to keep the bed and its foot walkway out of door swings and
        clear of the wardrobe;
      * not straight in line with the door when another wall works as well;
      * a side table each side of the head when there is room.
    openings: Door / Window objects (x0, y0, x1, y1 in original px); placed: fixtures already in the room."""
    xs = [p_[0] for p_ in r.polygon]
    ys = [p_[1] for p_ in r.polygon]
    X0, Y0, X1, Y1 = min(xs), min(ys), max(xs), max(ys)
    if min(X1 - X0, Y1 - Y0) < 6.5 * ppf:
        return []
    near = 1.0 * ppf

    def on_side(o, side) -> bool:                      # an opening in that wall of the room
        if side in ("top", "bottom"):
            wy = Y0 if side == "top" else Y1
            return min(abs(o.y0 - wy), abs(o.y1 - wy)) <= near and o.x1 > X0 and o.x0 < X1
        wx = X0 if side == "left" else X1
        return min(abs(o.x0 - wx), abs(o.x1 - wx)) <= near and o.y1 > Y0 and o.y0 < Y1

    doors = [o for o in openings if type(o).__name__ == "Door"]
    windows = [o for o in openings if type(o).__name__ == "Window"]
    taken = [_box(f) for f in placed]
    H, W = door_zone.shape

    def clash(x0, y0, x1, y1) -> float:
        a, b, c, d = max(0, int(y0 * k)), min(H, int(y1 * k)), max(0, int(x0 * k)), min(W, int(x1 * k))
        dz = float(door_zone[a:b, c:d].mean()) if b > a and d > c else 0.0
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        ov = sum(max(0.0, min(x1, t[2]) - max(x0, t[0])) * max(0.0, min(y1, t[3]) - max(y0, t[1])) for t in taken)
        return dz + ov / area

    sizes = BED_SIZES if master else BED_SIZES[1:]
    opposite = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
    # pairing: two side tables on one wall, a bed's width apart, mark where the bed head is - the bed
    # goes between them, as wide as the gap allows
    tables = [f for f in placed if f.icon == "side_table"]
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            # the wall comes from where they stand (a round table symbol has no telling rotation): a pair
            # side by side in x stands on the top or bottom wall, whichever is nearer
            horiz = abs(a.cx - b.cx) >= abs(a.cy - b.cy)
            if horiz:
                my = (a.cy + b.cy) / 2
                side = "top" if my - Y0 <= Y1 - my else "bottom"
            else:
                mx = (a.cx + b.cx) / 2
                side = "left" if mx - X0 <= X1 - mx else "right"
            size = max(a.w, a.d, b.w, b.d)
            gap = (abs(a.cx - b.cx) if horiz else abs(a.cy - b.cy)) - size
            off = abs((a.cy - b.cy) if horiz else (a.cx - b.cx))
            wall_d = abs(my - (Y0 if side == "top" else Y1)) if horiz else abs(mx - (X0 if side == "left" else X1))
            if not (3.0 * ppf <= gap <= 7.5 * ppf) or off > 0.6 * ppf or wall_d > 1.5 * ppf:
                continue
            bw = max(w for w, _ in BED_SIZES if w * ppf <= gap - 0.2 * ppf) * ppf                 if any(w * ppf <= gap - 0.2 * ppf for w, _ in BED_SIZES) else gap - 0.2 * ppf
            bl = 6.5 * ppf if bw >= 5.0 * ppf else 6.25 * ppf
            c = ((a.cx + b.cx) / 2) if horiz else ((a.cy + b.cy) / 2)
            if horiz:
                hy = Y0 if side == "top" else Y1
                cy = hy + bl / 2 if side == "top" else hy - bl / 2
                cx = c
            else:
                hx = X0 if side == "left" else X1
                cx = hx + bl / 2 if side == "left" else hx - bl / 2
                cy = c
            grp = f"bed-{r.id}"
            for t in (a, b):
                t.params = {**(t.params or {}), "group": grp}
            return [_fx(r.id, "bed", cx, cy, bw, bl, side, group=grp, source="planned")]
    step = ppf / 12.0                                   # one inch
    best = None
    for side in ("top", "bottom", "left", "right"):
        horiz = side in ("top", "bottom")
        L = (X1 - X0) if horiz else (Y1 - Y0)           # wall length
        D = (Y1 - Y0) if horiz else (X1 - X0)           # room depth from that wall
        door_wall = any(on_side(o, side) for o in doors)
        window_wall = any(on_side(o, side) for o in windows)
        for bw_ft, bl_ft in sizes:
            bw, bl = bw_ft * ppf, bl_ft * ppf
            if bl + FOOT_MIN * ppf > D or bw + SIDE_WALK * ppf > L:
                continue
            mid = (X0 + X1) / 2 if horiz else (Y0 + Y1) / 2
            lo, hi = (X0 if horiz else Y0) + bw / 2, (X1 if horiz else Y1) - bw / 2
            chosen = None
            for i in range(int(max(0.0, hi - lo) / step) + 2):
                c = min(max(mid + ((i + 1) // 2) * step * (1 if i % 2 else -1), lo), hi)
                if horiz:
                    hy = Y0 if side == "top" else Y1
                    by0, by1 = (hy, hy + bl) if side == "top" else (hy - bl, hy)
                    box = (c - bw / 2, by0, c + bw / 2, by1)
                    walk = (box[0], by0 if side == "top" else by0 - FOOT_MIN * ppf,
                            box[2], by1 + FOOT_MIN * ppf if side == "top" else by1)
                else:
                    hx = X0 if side == "left" else X1
                    bx0, bx1 = (hx, hx + bl) if side == "left" else (hx - bl, hx)
                    box = (bx0, c - bw / 2, bx1, c + bw / 2)
                    walk = (bx0 if side == "left" else bx0 - FOOT_MIN * ppf, box[1],
                            bx1 + FOOT_MIN * ppf if side == "left" else bx1, box[3])
                if _inside(m, k, *_shrink(box, 0.15 * ppf)) and clash(*walk) <= 0.03:
                    chosen = (c, box, abs(c - mid))
                    break
            if chosen is None:
                continue
            c, box, shift = chosen
            score = bw_ft * bl_ft                                   # the biggest bed the room allows
            score += 2.0 if D - bl >= FOOT_GOOD * ppf else 0.0      # a comfortable walkway at the foot
            score += 1.0 if L - bw >= 2 * SIDE_WALK * ppf else 0.0  # a walkway on both sides (a double)
            score -= 6.0 if door_wall else 0.0                      # head against the door's wall
            score -= 1.5 if window_wall else 0.0                    # head under a window
            for o in doors:                                         # straight in line with the door
                oc = (o.x0 + o.x1) / 2 if horiz else (o.y0 + o.y1) / 2
                if on_side(o, opposite[side]) and (box[0] if horiz else box[1]) <= oc <= (box[2] if horiz else box[3]):
                    score -= 1.0
            score -= shift / ppf * 0.3                              # off-centre on its wall
            if best is None or score > best[0]:
                best = (score, side, box, bw, bl)
            break                                                   # largest fitting size for this wall
    if best is None:
        return []
    _, side, (bx0, by0, bx1, by1), bw, bl = best
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    out = [_fx(r.id, "bed", cx, cy, bw, bl, side, group=f"bed-{r.id}", source="planned")]
    st = SIDE_TABLE * ppf
    for s_ in (-1, 1):
        off = (bw / 2 + st / 2 + 0.15 * ppf) * s_
        if side in ("top", "bottom"):
            hy = by0 if side == "top" else by1
            tx, ty = cx + off, hy + (st / 2 if side == "top" else -st / 2)
        else:
            hx = bx0 if side == "left" else bx1
            tx, ty = hx + (st / 2 if side == "left" else -st / 2), cy + off
        tb = (tx - st / 2, ty - st / 2, tx + st / 2, ty + st / 2)
        if _inside(m, k, *tb) and clash(*tb) <= 0.05:
            out.append(_fx(r.id, "side_table", tx, ty, st, st, side, group=f"bed-{r.id}", source="planned"))
    return out


RULES = {"bedroom": _bedroom, "servant": _bedroom, "living": _living, "dining": _dining, "toilet": _toilet,
         "study": _wardrobes}
