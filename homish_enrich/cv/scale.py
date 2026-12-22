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


# the largest side a room of each kind plausibly has (feet) - a "56'3"" toilet is an OCR misread of 5'6"
_WET_WORDS = ("TOI", "BATH", "WC", "POWDER", "UTILITY", "WASH", "FOYER", "DUCT", "PASSAGE", "STORE")


def plausible_dim(d: Dim, label: str | None) -> bool:
    """A room dimension a real apartment room can have: 2.5-40 ft a side, wet / small rooms <= 14 ft."""
    a, b = d.feet()
    if b is None or a is None:
        return False
    lo, hi = min(a, b), max(a, b)
    if lo < 2.5 or hi > 40:
        return False
    if label and any(w in label.upper() for w in _WET_WORDS) and hi > 14:
        return False
    return True


def plan_bounds(long_side_px: float) -> tuple[float, float]:
    """px/ft range for a drawn apartment: its long side is 18-110 ft."""
    return long_side_px / 110.0, long_side_px / 18.0


# share of the listed area that the drawn rooms' floor covers: carpet ~ room floors; built-up adds walls;
# super built-up adds common-area loading (~30 % in Bangalore projects)
_AREA_SHARE = {"carpet": 1.0, "built-up": 0.85, "builtup": 0.85, "plot": 0.9, "super built-up": 0.70,
               "super builtup": 0.70, "saleable": 0.70}


def from_area(room_px: float, area_sqft: float | None, area_type: str | None) -> float | None:
    """px/ft from the listing's area: the drawn room floors (px^2) against the expected floor (sq ft)."""
    if not area_sqft or area_sqft <= 0 or room_px <= 0:
        return None
    kind = (area_type or "").lower().replace(" area", "").strip()
    share = _AREA_SHARE.get(kind, 0.75)
    return math.sqrt(room_px / (area_sqft * share))


def solve(samples: list[tuple[Dim, float, float]], tol: float = 0.12,
          bounds: tuple[float, float] | None = None) -> tuple[float | None, list[int]]:
    """samples: (dimension, room width px, room height px). Returns (px_per_ft, inlier indices).
    bounds: the plausible px/ft range (estimates outside it are misreads); ties between equally large
    inlier sets go to the tighter one."""
    est = [(i, estimate(d, w, h)) for i, (d, w, h) in enumerate(samples)]
    est = [(i, e) for i, e in est if e and e > 0 and (bounds is None or bounds[0] <= e <= bounds[1])]
    if not est:
        return None, []
    vals = np.array([e for _, e in est])
    best_s, best_in, best_spread = None, [], math.inf
    for _, cand in est:                                  # RANSAC over every single-sample hypothesis
        inl = [i for i, e in est if abs(e / cand - 1) <= tol]
        vs = [e for i, e in est if i in inl]
        spread = float(np.std(np.log(vs))) if len(vs) > 1 else 1.0
        if len(inl) > len(best_in) or (len(inl) == len(best_in) and spread < best_spread):
            best_in, best_spread = inl, spread
            best_s = float(np.median(vs))
    if best_s is None:
        best_s = float(np.median(vals))
    return best_s, best_in
