"""
S6 Rooms (topology).

Barrier = walls + windows + closing segments across every door gap. Connected components of
the rest (4-connectivity, so diagonal leaks don't merge rooms) are the rooms; the ones touching the
border are the exterior. Balconies are often closed only by a thin railing, so the exterior gets a
second pass with long thin lines added as barriers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .scene import Room


@dataclass
class RoomMap:
    k: float
    labels: np.ndarray                       # int32 at work scale, 0 = barrier / exterior
    rooms: list[Room] = field(default_factory=list)
    by_label: dict[int, str] = field(default_factory=dict)
    small: list[tuple[int, int, int, int, int]] = field(default_factory=list)   # (x, y, w, h, label) work px

    def at(self, x: float, y: float) -> str | None:
        H, W = self.labels.shape
        xi, yi = int(x * self.k), int(y * self.k)
        if not (0 <= xi < W and 0 <= yi < H):
            return None
        return self.by_label.get(int(self.labels[yi, xi]))

    def mask(self, rid: str) -> np.ndarray:
        lab = next((l for l, r in self.by_label.items() if r == rid), None)
        return (self.labels == lab).astype(np.uint8) if lab is not None else np.zeros_like(self.labels, np.uint8)


def long_lines(mask: np.ndarray, length: int) -> np.ndarray:
    h = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    v = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    return h | v


def partitions(thin: np.ndarray, barrier: np.ndarray, k: float, length: int) -> np.ndarray:
    """Thin partitions (glass doors, light walls): long thin H/V lines that run from barrier to barrier
    and are not part of a regular series of parallel lines (wood-strip / tile floor patterns)."""
    out = np.zeros_like(thin)
    probe = max(2, int(2 * k))
    bar = cv2.dilate(barrier, np.ones((3, 3), np.uint8))
    for horizontal in (True, False):
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1) if horizontal else (1, length))
        lines = cv2.morphologyEx(thin & (1 - barrier), cv2.MORPH_OPEN, kern)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        cands = []
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            if horizontal:
                a = bar[y:y + h, max(0, x - probe):x].any()
                b = bar[y:y + h, x + w:x + w + probe].any()
                cands.append((i, y + h / 2, x, x + w, a and b))
            else:
                a = bar[max(0, y - probe):y, x:x + w].any()
                b = bar[y + h:y + h + probe, x:x + w].any()
                cands.append((i, x + w / 2, y, y + h, a and b))
        # floor patterns: chains of overlapping parallel lines, each within 12 px (original) of the next.
        # A chain of 4+ is a pattern - its first and last line included (they have only one neighbour).
        order = sorted(range(len(cands)), key=lambda q: cands[q][1])
        series: dict[int, int] = {}
        sid = 0
        for pos, q in enumerate(order):
            if q in series:
                continue
            sid += 1
            stack = [q]
            series[q] = sid
            while stack:
                a = stack.pop()
                _, ca, sa, ea, _ = cands[a]
                for b in order:
                    if b in series:
                        continue
                    _, cb, sb, eb, _ = cands[b]
                    if abs(cb - ca) <= 12 * k and min(ea, eb) - max(sa, sb) > 0.5 * min(ea - sa, eb - sb):
                        series[b] = sid
                        stack.append(b)
        size = {s_: sum(1 for v in series.values() if v == s_) for s_ in set(series.values())}
        for q, (i, c, s, e, ends) in enumerate(cands):
            if ends and size.get(series.get(q), 1) < 4:
                out[lbl == i] = 1
    return out


def _polygon(comp: np.ndarray, k: float, eps: float) -> list[list[float]]:
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps, True)
    return [[float(p[0][0]) / k, float(p[0][1]) / k] for p in c]


def _manhattan(poly: list[list[float]], tol: float) -> list[list[float]]:
    """Make nearly horizontal/vertical polygon edges exact."""
    if len(poly) < 3:
        return poly
    p = [list(q) for q in poly]
    n = len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        if abs(a[1] - b[1]) <= tol and abs(a[0] - b[0]) > tol:
            y = (a[1] + b[1]) / 2
            a[1] = b[1] = y
        elif abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) > tol:
            x = (a[0] + b[0]) / 2
            a[0] = b[0] = x
    return p


def segment(barrier: np.ndarray, thin: np.ndarray, k: float, prof: dict) -> RoomMap:
    r = prof["rooms"]
    part = partitions(thin, barrier, k, max(3, int(r["thin_line_len_px"] * k)))
    bar = cv2.dilate(barrier | part, np.ones((3, 3), np.uint8))
    free = (1 - bar).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    border = set(np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]])).tolist())
    min_area = r["min_room_area_px"] * k * k
    shaft_max = r["shaft_max_area_px"] * k * k
    out = np.zeros_like(lbl)
    rm = RoomMap(k=k, labels=out)
    nid = 0
    eps = 0.75 * k
    for i in range(1, n):
        if i in border:
            continue
        x, y, w, h, area = st[i]
        if area < 4 * k * k:
            continue
        if area < min_area:
            # small enclosed niche (side-table corner, duct): kept as a tiny room so its floor is drawn;
            # classified later (closet / shaft)
            out[lbl == i] = i
            rm.small.append((x, y, w, h, i))
            nid += 1
            rid = f"r{nid}"
            rm.by_label[i] = rid
            comp = (lbl[y:y + h, x:x + w] == i).astype(np.uint8)
            poly = [[px + x / k, py + y / k] for px, py in _polygon(comp, k, eps)]
            if len(poly) >= 3:
                rm.rooms.append(Room(id=rid, polygon=_manhattan(poly, 0.8), kind="unlabelled",
                                     area_px=float(area) / (k * k)))
            continue
        nid += 1
        rid = f"r{nid}"
        out[lbl == i] = i
        rm.by_label[i] = rid
        comp = (lbl[y:y + h, x:x + w] == i).astype(np.uint8)
        poly = [[px + x / k, py + y / k] for px, py in _polygon(comp, k, eps)]
        rm.rooms.append(Room(id=rid, polygon=_manhattan(poly, 0.8), area_px=float(area) / (k * k)))
    # exterior second pass: balconies / decks closed only by a thin railing
    exterior = np.isin(lbl, list(border - {0})).astype(np.uint8)
    rails = long_lines(thin, max(3, int(r["thin_line_len_px"] * k)))
    rails = cv2.dilate(rails, np.ones((3, 3), np.uint8))
    free2 = (exterior & (1 - rails)).astype(np.uint8)
    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(free2, connectivity=4)
    border2 = set(np.unique(np.concatenate([lbl2[0], lbl2[-1], lbl2[:, 0], lbl2[:, -1]])).tolist())
    base = int(lbl.max()) + 1
    for j in range(1, n2):
        if j in border2:
            continue
        x, y, w, h, area = st2[j]
        if area < min_area:
            continue
        lab = base + j
        nid += 1
        rid = f"r{nid}"
        out[lbl2 == j] = lab
        rm.by_label[lab] = rid
        comp = (lbl2[y:y + h, x:x + w] == j).astype(np.uint8)
        poly = [[px + x / k, py + y / k] for px, py in _polygon(comp, k, eps)]
        rm.rooms.append(Room(id=rid, polygon=_manhattan(poly, 0.8), kind="outdoor_candidate",
                             area_px=float(area) / (k * k)))
    # exterior third pass: a room whose outer wall has a gap with nothing drawn in it (a window the
    # detector missed, a glazed corner) leaks into the outside. Bridge the gaps between collinear wall
    # ends - horizontal walls along x, vertical walls along y, up to about a window's width - and take what
    # becomes enclosed as candidates; only a labelled one becomes a room (classify), so recesses of the
    # building outline stay outside.
    ys_, xs_ = np.nonzero(bar)
    if ys_.size:
        span = max(int(xs_.max() - xs_.min()), int(ys_.max() - ys_.min()))
        g = max(5, int(0.10 * span)) | 1
        bridged = cv2.morphologyEx(bar, cv2.MORPH_CLOSE, np.ones((1, g), np.uint8))
        bridged |= cv2.morphologyEx(bar, cv2.MORPH_CLOSE, np.ones((g, 1), np.uint8))
        rest = ((out == 0) & (bridged == 0)).astype(np.uint8)
        n3, lbl3, st3, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
        border3 = set(np.unique(np.concatenate([lbl3[0], lbl3[-1], lbl3[:, 0], lbl3[:, -1]])).tolist())
        base3 = int(out.max()) + 1
        for j in range(1, n3):
            if j in border3:
                continue
            x, y, w, h, area = st3[j]
            if area < min_area:
                continue
            lab = base3 + j
            nid += 1
            rid = f"r{nid}"
            out[lbl3 == j] = lab
            rm.by_label[lab] = rid
            comp = (lbl3[y:y + h, x:x + w] == j).astype(np.uint8)
            poly = [[px + x / k, py + y / k] for px, py in _polygon(comp, k, eps)]
            rm.rooms.append(Room(id=rid, polygon=_manhattan(poly, 0.8), kind="outdoor_candidate",
                                 area_px=float(area) / (k * k)))
    rm.labels = out
    del shaft_max
    return rm


def recover(rm: RoomMap, barrier: np.ndarray, x: float, y: float,
            fractions=(0.10, 0.15, 0.20, 0.25)) -> str | None:
    """A room label that lands outside every room proves a room is there: its walls leak to the outside
    through gaps nothing was detected in (missed windows, a corner drawn open). Bridge the gaps between
    collinear wall ends, a little more each try, until the label is enclosed in a region of room size
    (0.5-30 % of the plan's extent); add that region as a room. Returns its id."""
    k = rm.k
    H, W = rm.labels.shape
    xi, yi = int(x * k), int(y * k)
    if not (0 <= xi < W and 0 <= yi < H):
        return None
    bar = cv2.dilate(barrier, np.ones((3, 3), np.uint8))
    ys_, xs_ = np.nonzero(bar)
    if not ys_.size:
        return None
    span_w, span_h = int(xs_.max() - xs_.min()), int(ys_.max() - ys_.min())
    span = max(span_w, span_h)
    plan = float(span_w * span_h)
    for f in fractions:
        g = max(5, int(f * span)) | 1
        closed = cv2.morphologyEx(bar, cv2.MORPH_CLOSE, np.ones((1, g), np.uint8))
        closed |= cv2.morphologyEx(bar, cv2.MORPH_CLOSE, np.ones((g, 1), np.uint8))
        free = ((rm.labels == 0) & (closed == 0)).astype(np.uint8)
        if not free[yi, xi]:
            continue
        n, lbl, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
        j = int(lbl[yi, xi])
        bx, by, bw, bh, area = st[j]
        touches = bx == 0 or by == 0 or bx + bw >= W or by + bh >= H
        if touches or not (0.005 * plan <= area <= 0.30 * plan):
            continue
        lab = int(rm.labels.max()) + 1
        rid = f"r{len(rm.rooms) + 1}x"
        rm.labels[lbl == j] = lab
        rm.by_label[lab] = rid
        comp = (lbl[by:by + bh, bx:bx + bw] == j).astype(np.uint8)
        poly = [[px + bx / k, py + by / k] for px, py in _polygon(comp, k, 0.75 * k)]
        rm.rooms.append(Room(id=rid, polygon=_manhattan(poly, 0.8), area_px=float(area) / (k * k)))
        return rid
    return None


OUTDOOR = ["BAL", "BALCONY", "DECK", "TERRACE", "SIT OUT", "SITOUT", "VERANDAH", "GARDEN", "PORCH", "OTS"]
SERVICE = ["UTILITY", "UTILITIES", "WASH", "SERVICE", "DUCT", "SHAFT", "STORE", "LIFT"]


def classify(rooms: list[Room], label_of) -> None:
    """Room kind from its labels (lexicon); unlabelled rooms by shape."""
    for r in rooms:
        labels = " ".join(label_of(tid) or "" for tid in r.text_ids).upper()
        if any(w in labels for w in OUTDOOR):
            r.kind = "outdoor"
        elif any(w in labels for w in SERVICE):
            r.kind = "service"
        elif labels.strip():
            r.kind = "room"
        elif r.kind == "outdoor_candidate":
            r.kind = "drop"                    # enclosed exterior area with no label: not part of the unit
        else:
            xs = [p[0] for p in r.polygon] or [0]
            ys = [p[1] for p in r.polygon] or [0]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            r.kind = "passage" if (min(w, h) > 0 and max(w, h) / min(w, h) > 2.5) or r.area_px < 1200 else "unlabelled"
