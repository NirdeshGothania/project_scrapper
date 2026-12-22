"""S9 Symbols: entrance marker, shafts/ducts (box with an X), north arrow."""

from __future__ import annotations

import math
import re

import cv2
import numpy as np

from .scene import Symbol


def entrance(mask: np.ndarray, k: float) -> Symbol | None:
    """The entrance marker: a solid red TRIANGLE. Red-ish furniture, brick or terracotta tiles of other
    drawing styles pass the colour test too, so the shape decides: the component must fill its minimum
    enclosing triangle (>= 75 %) and be a compact symbol (not a strip)."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    best = None
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 12 * k * k or max(w, h) > 3.5 * min(w, h):
            continue
        comp = (lbl == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c0 = max(cnts, key=cv2.contourArea)
        tri_area, _ = cv2.minEnclosingTriangle(c0)
        fill = cv2.contourArea(c0) / max(1e-6, tri_area)
        if fill >= 0.75 and (best is None or area > best[0]):
            best = (area, c0)
    if best is None:
        return None
    c = best[1]
    peri = cv2.arcLength(c, True)
    tri = cv2.approxPolyDP(c, 0.06 * peri, True)
    if len(tri) != 3:
        _, tri = cv2.minEnclosingTriangle(c)
        tri = tri.reshape(-1, 1, 2)
    pts = [[float(p[0][0]) / k, float(p[0][1]) / k] for p in tri]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    apex = max(pts, key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
    return Symbol(kind="entrance", polygon=pts, angle=math.degrees(math.atan2(apex[1] - cy, apex[0] - cx)))


def shafts(small: list[tuple[int, int, int, int, int]], ink: np.ndarray, k: float) -> list[Symbol]:
    """Small closed regions with two diagonals inside = shaft / duct."""
    out = []
    for x, y, w, h, _ in small:
        if w < 3 * k or h < 3 * k or max(w, h) > 4 * min(w, h):
            continue
        pad = int(k)
        sub = ink[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        lines = cv2.HoughLinesP(sub * 255, 1, np.pi / 180, threshold=max(8, int(min(w, h) * 0.4)),
                                minLineLength=int(min(w, h) * 0.5), maxLineGap=int(k))
        if lines is None:
            continue
        angs = [abs(math.degrees(math.atan2(l[3] - l[1], l[2] - l[0]))) % 180 for l in lines[:, 0]]
        d1 = any(25 <= a <= 65 for a in angs)
        d2 = any(115 <= a <= 155 for a in angs)
        if d1 and d2:
            out.append(Symbol(kind="shaft", polygon=[[x / k, y / k], [(x + w) / k, y / k],
                                                     [(x + w) / k, (y + h) / k], [x / k, (y + h) / k]]))
    return out


def north_from_text(groups) -> Symbol | None:
    """A lone "N" in the plan is taken as the north arrow label."""
    for g in groups:
        texts = [re.sub(r"[^A-Z]", "", r.text.upper()) for r in g.readings]
        if texts and sum(t == "N" for t in texts) > len(texts) / 2:
            x0, y0, x1, y1 = g.box
            s = max(x1 - x0, y1 - y0) * 1.5
            cx, cy = (x0 + x1) / 2, y1 + s * 0.8
            return Symbol(kind="north", polygon=[[cx, cy - s], [cx + s * 0.4, cy + s * 0.5], [cx, cy + s * 0.2],
                                                 [cx - s * 0.4, cy + s * 0.5]], angle=-90.0)
    return None
