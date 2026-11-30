"""
S4 Windows + S5 Doors / openings.

Windows: window-colour components that are long and thin, snapped into the band of the wall they
sit in. Doors: rays cast from every wall end along the wall axis; a gap of door width that ends at
another wall is a door/opening. Leaf + swing: four hypotheses per gap (2 hinges x 2 sides) scored by
how much thin ink lies on the quarter arc / the open leaf. Nothing is invented unless
door_swings = "inferred" (then the guess is marked `inferred`).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .scene import Door, Wall, Window


def find_windows(window_mask: np.ndarray, walls: list[Wall], k: float, prof: dict) -> list[Window]:
    o = prof["openings"]
    n, lbl, st, _ = cv2.connectedComponentsWithStats(window_mask, connectivity=8)
    out: list[Window] = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < o["window_min_area_px"] * k * k:
            continue
        if max(w, h) / max(1, min(w, h)) < o["window_min_aspect"]:
            continue
        x0, y0, x1, y1 = x / k, y / k, (x + w) / k, (y + h) / k
        orient = "h" if w >= h else "v"
        band = _wall_band(x0, y0, x1, y1, orient, walls)
        if band:
            if orient == "h":
                y0, y1 = band
            else:
                x0, x1 = band
        out.append(Window(x0, y0, x1, y1, orient))
    return out


def _wall_band(x0, y0, x1, y1, orient, walls: list[Wall]):
    """Perpendicular extent of the closest collinear wall (so the window fills the wall thickness)."""
    best, best_d = None, None
    for w in walls:
        if w.orient != orient or max(w.x1 - w.x0, w.y1 - w.y0) < 1.5 * w.thickness:
            continue
        if orient == "h":
            c, wc = (y0 + y1) / 2, (w.y0 + w.y1) / 2
            gap = max(w.x0 - x1, x0 - w.x1, 0)
            lim = 3 * w.thickness
        else:
            c, wc = (x0 + x1) / 2, (w.x0 + w.x1) / 2
            gap = max(w.y0 - y1, y0 - w.y1, 0)
            lim = 3 * w.thickness
        d = abs(c - wc)
        if d <= max(w.thickness, 2.0) and gap <= lim and (best_d is None or d + gap < best_d):
            best, best_d = w, d + gap
    if best is None:
        return None
    return (best.y0, best.y1) if orient == "h" else (best.x0, best.x1)


def gap_limits(walls: list[Wall], prof: dict) -> tuple[float, float]:
    o = prof["openings"]
    if o.get("door_min_px") and o.get("door_max_px"):
        return o["door_min_px"], o["door_max_px"]
    inner = [w.thickness for w in walls if w.kind == "inner" and max(w.x1 - w.x0, w.y1 - w.y0) > 2 * w.thickness]
    t = float(np.median(inner)) if inner else (float(np.median([w.thickness for w in walls])) if walls else 4.0)
    return o["door_min_x_wall"] * t, o["door_max_x_wall"] * t


def find_door_gaps(barrier: np.ndarray, walls: list[Wall], k: float, gmin: float, gmax: float) -> list[Door]:
    """barrier: walls + windows at work scale. Returns gaps in ORIGINAL pixels."""
    H, W = barrier.shape
    doors: list[Door] = []
    for w in walls:
        length = max(w.x1 - w.x0, w.y1 - w.y0)
        if length < 1.2 * w.thickness or w.thickness < 1.0:
            continue
        horiz = w.orient == "h"
        a0, a1 = (int(round(w.y0 * k)), int(round(w.y1 * k))) if horiz else (int(round(w.x0 * k)), int(round(w.x1 * k)))
        pad = max(1, int(round((a1 - a0) * 0.2)))
        a0i, a1i = a0 + pad, a1 - pad
        if a1i <= a0i:
            continue
        for direction in (-1, 1):
            if horiz:
                start = int(round(w.x1 * k)) if direction > 0 else int(round(w.x0 * k)) - 1
                lim = W
            else:
                start = int(round(w.y1 * k)) if direction > 0 else int(round(w.y0 * k)) - 1
                lim = H
            stop = start + direction * int(gmax * k + 2)
            lo, hi = (start, min(lim, stop)) if direction > 0 else (max(-1, stop), start)
            if direction > 0 and lo >= lim or direction < 0 and hi < 0:
                continue
            if horiz:
                seg = barrier[a0i:a1i, max(0, lo + (1 if direction < 0 else 0)):hi + (1 if direction < 0 else 0)]
                prof_ = seg.mean(axis=0) if seg.size else np.zeros(0)
            else:
                seg = barrier[max(0, lo + (1 if direction < 0 else 0)):hi + (1 if direction < 0 else 0), a0i:a1i]
                prof_ = seg.mean(axis=1) if seg.size else np.zeros(0)
            if direction < 0:
                prof_ = prof_[::-1]
            # a ragged wall end may still show a few wall pixels: skip at most ~1.5 px of them; a longer
            # run means the ray started inside a junction, so this end is not a gap
            free = np.flatnonzero(prof_ < 0.5)
            if free.size == 0 or free[0] > 1.5 * k:
                continue
            g0 = int(free[0])
            hits = np.flatnonzero(prof_[g0:] >= 0.5)
            if hits.size == 0:
                continue
            d = int(hits[0])
            if not (gmin * k <= d <= gmax * k):
                continue
            if horiz:
                gx0 = (start + g0) / k if direction > 0 else (start + 1 - g0 - d) / k
                gap = (gx0, w.y0, gx0 + d / k, w.y1)
            else:
                gy0 = (start + g0) / k if direction > 0 else (start + 1 - g0 - d) / k
                gap = (w.x0, gy0, w.x1, gy0 + d / k)
            doors.append(Door(*gap, orient=w.orient))
    return _dedupe(doors)


def split_glazing(gaps: list[Door], thin: np.ndarray, k: float, door_max: float,
                  min_cover: float = 0.7) -> tuple[list[Window], list[Door]]:
    """Gaps whose wall band is crossed by thin lines running along most of the gap are windows (glazing
    drawn as two or three parallel lines); the others are doors - kept only up to door width."""
    H, W = thin.shape
    windows, doors = [], []
    for g in gaps:
        x0, y0, x1, y1 = (int(round(v * k)) for v in (g.x0, g.y0, g.x1, g.y1))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        band = thin[y0:y1, x0:x1]
        glazing = False
        if band.size and min(band.shape) > 0:
            # fraction of the gap length each line (row for an h wall, column for a v wall) covers
            cover = band.mean(axis=1) if g.orient == "h" else band.mean(axis=0)
            glazing = int((cover >= min_cover).sum()) >= max(1, int(0.6 * k))   # a line >= ~0.6 px thick
        if glazing:
            windows.append(Window(g.x0, g.y0, g.x1, g.y1, g.orient))
        elif g.width <= door_max:
            doors.append(g)
    return windows, doors


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _dedupe(doors: list[Door]) -> list[Door]:
    out: list[Door] = []
    for d in sorted(doors, key=lambda d: -d.width):
        r = (d.x0, d.y0, d.x1, d.y1)
        if not any(_iou(r, (o.x0, o.y0, o.x1, o.y1)) > 0.3 for o in out):
            out.append(d)
    return out


def _hypotheses(d: Door):
    """(hinge, side, arc points, leaf points) for the 4 ways a door in this gap can open."""
    r = d.width
    out = []
    if d.orient == "h":
        yc = (d.y0 + d.y1) / 2
        jambs = [((d.x0, yc), 1), ((d.x1, yc), -1)]          # (hinge, direction toward the other jamb)
    else:
        xc = (d.x0 + d.x1) / 2
        jambs = [((xc, d.y0), 1), ((xc, d.y1), -1)]
    ts = np.linspace(0.12, 0.88, 20)
    for (hx, hy), along in jambs:
        for side in (1, -1):
            arc, leaf = [], []
            for t in ts:
                ang = t * math.pi / 2
                if d.orient == "h":
                    arc.append((hx + along * r * math.cos(ang), hy + side * r * math.sin(ang)))
                    leaf.append((hx, hy + side * r * t))
                else:
                    arc.append((hx + side * r * math.sin(ang), hy + along * r * math.cos(ang)))
                    leaf.append((hx + side * r * t, hy))
            out.append(([hx, hy], side, arc, leaf))
    return out


def detect_swings(doors: list[Door], thin_ink: np.ndarray, k: float, min_cov: float):
    """Mark doors whose leaf or arc is drawn in the original (thin_ink: thin lines minus walls)."""
    H, W = thin_ink.shape
    ink = cv2.dilate(thin_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * k) | 1,) * 2))

    def cov(pts):
        hit = 0
        for x, y in pts:
            xi, yi = int(round(x * k)), int(round(y * k))
            if 0 <= xi < W and 0 <= yi < H and ink[yi, xi]:
                hit += 1
        return hit / len(pts)

    def scaled(pts, hinge, f):
        hx, hy = hinge
        return [(hx + (x - hx) * f, hy + (y - hy) * f) for x, y in pts]
    for d in doors:
        best = None
        t = (d.y1 - d.y0) if d.orient == "h" else (d.x1 - d.x0)        # wall thickness at the gap
        for hinge, side, arc, leaf in _hypotheses(d):
            # the arc is drawn from the wall face, not its centre line, and the drawn radius is the leaf
            # length, not exactly the measured gap: search a small neighbourhood of both
            best_h = None
            for off in (0.0, side * t / 2, -side * t / 2):
                for f in (0.9, 1.0, 1.1):
                    shift = (0.0, off) if d.orient == "h" else (off, 0.0)
                    h2 = (hinge[0] + shift[0], hinge[1] + shift[1])
                    a2 = [(h2[0] + (x - hinge[0]) * f, h2[1] + (y - hinge[1]) * f) for x, y in arc]
                    l2 = [(h2[0] + (x - hinge[0]) * f, h2[1] + (y - hinge[1]) * f) for x, y in leaf]
                    arc_cov = cov(a2)
                    if best_h is None or arc_cov > best_h[0]:
                        best_h = (arc_cov, cov(l2), a2, h2)
            arc_cov, leaf_cov, a2, h2 = best_h
            # control: concentric arcs inside the swing. A floor texture (stripes, tiles) covers them
            # too; a real door arc does not. A drawn door has its leaf AND its arc.
            control = max(cov(scaled(a2, h2, 0.6)), cov(scaled(a2, h2, 0.8)))
            s = arc_cov - control if (arc_cov >= min_cov and leaf_cov >= 0.5) else 0.0
            if best is None or s > best[0]:
                best = (s, hinge, side)
        if best and best[0] >= 0.25:
            d.detected, d.hinge, d.swing = True, best[1], best[2]


PRIVATE = ["TOI", "TOILET", "BATH", "WC", "POWDER", "BED", "MASTER", "KITCHEN", "UTILITY", "STUDY", "SERVANT",
           "POOJA", "STORE", "DRESS", "BAL"]


def infer_swings(doors: list[Door], room_at, room_label):
    """door_swings = "inferred": hinge at the first jamb, leaf opening into the more private room."""
    for d in doors:
        if d.detected:
            continue
        cx, cy = (d.x0 + d.x1) / 2, (d.y0 + d.y1) / 2
        off = (d.y1 - d.y0 if d.orient == "h" else d.x1 - d.x0) / 2 + 2.5
        sides = {}
        for side in (1, -1):
            p = (cx, cy + side * off) if d.orient == "h" else (cx + side * off, cy)
            sides[side] = room_at(*p)
        if sides[1] is None and sides[-1] is None:
            continue

        def rank(rid):
            label = (room_label(rid) or "").upper()
            for i, key in enumerate(PRIVATE):
                if key in label:
                    return i
            return len(PRIVATE) + (0 if rid else 10)
        side = min((1, -1), key=lambda s: rank(sides[s]))
        d.hinge = [d.x0, (d.y0 + d.y1) / 2] if d.orient == "h" else [(d.x0 + d.x1) / 2, d.y0]
        d.swing, d.inferred = side, True
