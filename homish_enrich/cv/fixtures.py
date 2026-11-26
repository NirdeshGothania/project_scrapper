"""
S8 Furniture and fixtures ("trace" mode).

Inside each room: thin ink + furniture colours, minus walls, windows, text and door swings.
Periodic floor patterns (wood stripes, tile grids) are found as series of long, evenly spaced
lines and removed; what is left is traced into flat silhouettes + internal detail strokes.
"""

from __future__ import annotations

import cv2
import numpy as np

from .scene import Fixture


def _periodic_lines(mask: np.ndarray, horizontal: bool, min_len: int, min_lines: int = 4) -> np.ndarray:
    """Pixels of long parallel lines that repeat at a regular spacing (a floor pattern)."""
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1) if horizontal else (1, min_len))
    lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    prof = lines.any(axis=1 if horizontal else 0)
    idx = np.flatnonzero(prof)
    if idx.size == 0:
        return np.zeros_like(mask)
    # runs of rows/cols -> line centres
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    runs = np.split(idx, splits)
    centres = np.array([r.mean() for r in runs])
    if len(centres) < min_lines:
        return np.zeros_like(mask)
    d = np.diff(centres)
    med = np.median(d)
    if med <= 0:
        return np.zeros_like(mask)
    regular = np.zeros(len(centres), bool)
    for i, di in enumerate(d):
        if abs(di - med) <= 0.25 * med:
            regular[i] = regular[i + 1] = True
    if regular.sum() < min_lines:
        return np.zeros_like(mask)
    out = np.zeros_like(mask)
    for r, ok in zip(runs, regular):
        if ok:
            if horizontal:
                out[r[0]:r[-1] + 1] = lines[r[0]:r[-1] + 1]
            else:
                out[:, r[0]:r[-1] + 1] = lines[:, r[0]:r[-1] + 1]
    return out


def remove_patterns(ink: np.ndarray, prof: dict) -> np.ndarray:
    H, W = ink.shape
    span = prof["fixtures"]["pattern_span"]
    out = ink.copy()
    for horizontal in (True, False):
        L = max(5, int(span * 0.5 * (W if horizontal else H)))
        pat = _periodic_lines(ink, horizontal, L)
        if pat.any():
            out &= 1 - cv2.dilate(pat, np.ones((3, 3), np.uint8))
    return out


def extract(ink: np.ndarray, rooms, roommap, k: float, prof: dict) -> tuple[list[Fixture], np.ndarray]:
    """ink: candidate fixture ink at work scale (already without walls/windows/text/doors)."""
    min_area = prof["fixtures"]["min_area_px"] * k * k
    fixtures: list[Fixture] = []
    all_ink = np.zeros_like(ink)
    eps = 0.6 * k
    for r in rooms:
        if r.kind not in ("room", "passage", "unlabelled"):
            continue
        m = roommap.mask(r.id)
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = (ink[y0:y1, x0:x1] & m[y0:y1, x0:x1]).astype(np.uint8)
        if not sub.any():
            continue
        sub = remove_patterns(sub, prof)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        keep = np.zeros(n, np.uint8)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
        sub = keep[lbl]
        if not sub.any():
            continue
        all_ink[y0:y1, x0:x1] |= sub
        blobs = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * k) | 1,) * 2))
        cnts, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < min_area * 2:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            outline = cv2.approxPolyDP(c, eps, True)
            region = sub[by:by + bh, bx:bx + bw]
            dets, _ = cv2.findContours(region, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            details = []
            for dc in dets:
                if cv2.arcLength(dc, True) < 4 * k:
                    continue
                dc = cv2.approxPolyDP(dc, eps, True)
                details.append([[(float(p[0][0]) + bx + x0) / k, (float(p[0][1]) + by + y0) / k] for p in dc])
            fixtures.append(Fixture(room_id=r.id,
                                    outline=[[(float(p[0][0]) + x0) / k, (float(p[0][1]) + y0) / k] for p in outline],
                                    details=details[:40]))
    return fixtures, all_ink
