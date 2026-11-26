"""
S10 Scale and consistency solver.

Every room with one label and an "a x b" dimension gives an estimate of pixels-per-foot. A robust
median (with inlier refinement) gives the plan scale. The scale then
  1. picks between readings of an ambiguous dimension (10'6" vs 1'06"),
  2. flags dimensions that disagree with the drawn room (OCR read 5'6" where the plan says 5'0"),
  3. checks door widths for plausibility.
"""

from __future__ import annotations

import math

import numpy as np

from .text import Dim


def poly_box(poly: list[list[float]]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def poly_area(poly: list[list[float]]) -> float:
    if len(poly) < 3:
        return 0.0
    a = 0.0
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        a += x0 * y1 - x1 * y0
    return abs(a) / 2


def rect_fill(poly) -> float:
    x0, y0, x1, y1 = poly_box(poly)
    box = (x1 - x0) * (y1 - y0)
    return poly_area(poly) / box if box > 0 else 0.0


def ratio_error(d: Dim, w: float, h: float) -> float:
    a, b = d.feet()
    if b is None or a <= 0 or b <= 0 or w <= 0 or h <= 0:
        return math.inf
    r = math.log(w / h)
    return min(abs(r - math.log(a / b)), abs(r - math.log(b / a)))


def scale_error(d: Dim, w: float, h: float, s: float) -> float:
    a, b = d.feet()
    if s <= 0 or a <= 0:
        return math.inf
    if b is None:
        return abs(min(w, h) / s - a) / a
    e1 = max(abs(w / s - a) / a, abs(h / s - b) / b)
    e2 = max(abs(w / s - b) / b, abs(h / s - a) / a)
    return min(e1, e2)


def estimate(d: Dim, w: float, h: float) -> float | None:
    a, b = d.feet()
    if b is None or a <= 0 or b <= 0:
        return None
    if abs(math.log(w / h) - math.log(a / b)) <= abs(math.log(w / h) - math.log(b / a)):
        return (w / a + h / b) / 2
    return (w / b + h / a) / 2


def solve(samples: list[tuple[Dim, float, float]], tol: float = 0.12) -> tuple[float | None, list[int]]:
    """samples: (dimension, room width px, room height px). Returns (px_per_ft, inlier indices)."""
    est = [(i, estimate(d, w, h)) for i, (d, w, h) in enumerate(samples)]
    est = [(i, e) for i, e in est if e and e > 0]
    if not est:
        return None, []
    vals = np.array([e for _, e in est])
    best_s, best_in = None, []
    for _, cand in est:                                  # RANSAC over every single-sample hypothesis
        inl = [i for i, e in est if abs(e / cand - 1) <= tol]
        if len(inl) > len(best_in):
            best_in = inl
            best_s = float(np.median([e for i, e in est if i in inl]))
    if best_s is None:
        best_s = float(np.median(vals))
    return best_s, best_in
