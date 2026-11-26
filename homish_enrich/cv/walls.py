"""
S3 Walls.

1. Separate walls from text / thin lines by stroke width: distance transform -> ridge thickness
   histogram -> Otsu split -> morphological opening just under the thinnest wall.
2. Vectorise Manhattan-first: horizontal / vertical openings with long line kernels, then a
   run-length rectangle cover of each part (rows with the same run become one rectangle).
3. Snap: rectangle edges are clustered in 1D so collinear walls align and junctions meet exactly.
4. Thickness classes (outer / inner) and a confidence: IoU of the rectangles vs the wall mask.
"""

from __future__ import annotations

import cv2
import numpy as np

from .scene import Wall


def _rect_kernel(w: int, h: int):
    return cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, int(w)), max(1, int(h))))


def stroke_threshold(dark: np.ndarray, k: float, prof: dict) -> tuple[float, dict]:
    """Stroke width (work px) that separates text/lines from walls."""
    w = prof["walls"]
    default = w["min_stroke_px"] * k
    if not w.get("auto_stroke", True) or dark.sum() < 100:
        return default, {"stroke_split": default, "auto": False}
    dt = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 0.5)
    thick = (2 * dt[ridge]).astype(np.float32)
    if thick.size < 50:
        return default, {"stroke_split": default, "auto": False}
    hist, edges = np.histogram(thick, bins=64, range=(0, max(8 * k, float(thick.max()) + 1)))
    # Otsu on the thickness histogram
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    best_t, best_v = default, -1.0
    for i in range(1, len(p)):
        w0, w1 = p[:i].sum(), p[i:].sum()
        if w0 < 1e-3 or w1 < 1e-3:
            continue
        m0, m1 = (p[:i] * centers[:i]).sum() / w0, (p[i:] * centers[i:]).sum() / w1
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best_v:
            best_v, best_t = v, edges[i]
    # Otsu tends to split OUTER from INNER walls (the two heaviest peaks) when text is sparse; the
    # profile's minimum wall stroke is the upper bound - auto may only make the split finer
    t = float(np.clip(min(best_t, default), 1.5 * k, 4.0 * k))
    return t, {"stroke_split": round(t / k, 2), "auto": True}


def wall_mask(dark: np.ndarray, k: float, prof: dict) -> tuple[np.ndarray, dict]:
    t, info = stroke_threshold(dark, k, prof)
    ksz = max(3, int(round(t)) | 1)
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _rect_kernel(ksz, ksz))
    walls = dark & cv2.dilate(opened, np.ones((3, 3), np.uint8))      # restore jaggy edges, not text
    n, lbl, st, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= prof["walls"]["min_wall_area_px"] * k * k
    walls = keep[lbl]
    info["open_kernel"] = ksz
    return walls, info


def _runs(row: np.ndarray):
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def rect_cover(mask: np.ndarray, tol: int = 3) -> list[tuple[int, int, int, int]]:
    """Cover a binary mask with axis-aligned rectangles: consecutive rows whose run has (nearly) the
    same start/end become one rectangle. Returns (x0, y0, x1, y1) with exclusive x1/y1."""
    rects: list[tuple[int, int, int, int]] = []
    ys = np.flatnonzero(mask.any(axis=1))
    if ys.size == 0:
        return rects
    active: list[dict] = []
    prev_y = None
    for y in ys.tolist():
        if prev_y is not None and y != prev_y + 1:          # empty rows close everything
            for a in active:
                rects.append(_close(a, prev_y + 1))
            active = []
        runs = _runs(mask[y])
        used = [False] * len(active)
        nxt = []
        for s, e in runs:
            hit = None
            for i, a in enumerate(active):
                if not used[i] and abs(a["s"] - s) <= tol and abs(a["e"] - e) <= tol:
                    hit = i
                    break
            if hit is None:
                nxt.append({"y0": y, "ss": [s], "es": [e], "s": s, "e": e})
            else:
                used[hit] = True
                a = active[hit]
                a["ss"].append(s)
                a["es"].append(e)
                nxt.append(a)
        for i, a in enumerate(active):
            if not used[i]:
                rects.append(_close(a, y))
        active = nxt
        prev_y = y
    for a in active:
        rects.append(_close(a, prev_y + 1))
    return rects


def _close(a: dict, y_end: int) -> tuple[int, int, int, int]:
    return int(np.median(a["ss"])), a["y0"], int(np.median(a["es"])), y_end


def cluster_1d(values: list[float], weights: list[float], tol: float) -> dict[float, float]:
    """1D clustering with a span limit (no member further than `tol` from the first one) ->
    {value: weighted cluster centre}. A span limit, not single linkage: ragged edges of a thin wall
    (y, y+2, y+4 ...) must not chain its top and bottom edge into one cluster."""
    if not values:
        return {}
    order = np.argsort(values)
    out: dict[float, float] = {}
    group = [order[0]]

    def flush(g):
        vs = np.array([values[i] for i in g])
        ws = np.array([max(1e-6, weights[i]) for i in g])
        c = float((vs * ws).sum() / ws.sum())
        for i in g:
            out[values[i]] = c
    for i in order[1:]:
        if values[i] - values[group[0]] <= tol:
            group.append(i)
        else:
            flush(group)
            group = [i]
    flush(group)
    return out


def snap_rects(rects: list[tuple[float, float, float, float]], tol: float) -> list[tuple[float, float, float, float]]:
    xs, xw, ys, yw = [], [], [], []
    for x0, y0, x1, y1 in rects:
        xs += [x0, x1]
        xw += [y1 - y0] * 2
        ys += [y0, y1]
        yw += [x1 - x0] * 2
    mx, my = cluster_1d(xs, xw, tol), cluster_1d(ys, yw, tol)
    out = []
    for x0, y0, x1, y1 in rects:
        r = (mx[x0], my[y0], mx[x1], my[y1])
        if r[2] - r[0] >= 1 and r[3] - r[1] >= 1:
            out.append(r)
    return out


def rasterize(rects, shape, scale: float = 1.0) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    for r in rects:
        x0, y0, x1, y1 = (r.x0, r.y0, r.x1, r.y1) if hasattr(r, "x0") else r
        cv2.rectangle(m, (int(round(x0 * scale)), int(round(y0 * scale))),
                      (int(round(x1 * scale)) - 1, int(round(y1 * scale)) - 1), 1, -1)
    return m


def _merge_contained(rects):
    """Drop rectangles fully inside another one."""
    rects = sorted(rects, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))
    out = []
    for r in rects:
        if not any(o[0] <= r[0] + 0.5 and o[1] <= r[1] + 0.5 and o[2] >= r[2] - 0.5 and o[3] >= r[3] - 0.5 for o in out):
            out.append(r)
    return out


def _drop_slivers(rects, tmin: float, k: float):
    """Thin rectangles lying along a real wall (left over from ragged JPEG edges) are dropped - they
    add nothing visible and would look like walls of their own to the door / thickness logic."""
    thick = lambda r: min(r[2] - r[0], r[3] - r[1])  # noqa: E731
    lim = 0.5 * tmin
    m = 1.5 * k
    out = []
    for r in rects:
        if thick(r) >= lim:
            out.append(r)
            continue
        beside = any(o is not r and thick(o) >= lim and o[0] - m <= r[2] and r[0] <= o[2] + m
                     and o[1] - m <= r[3] and r[1] <= o[3] + m for o in rects)
        if not beside:
            out.append(r)
    return out


def _drop_isolated(rects, tmin: float, k: float):
    """A small wall piece touching no other wall is a scrap of dark furniture ink (a handle, a lamp),
    not a wall - drop it. Real short walls (stubs, shaft boxes) touch other walls."""
    m = 1.0 * k
    out = []
    for r in rects:
        small = max(r[2] - r[0], r[3] - r[1]) < 3.0 * tmin
        touching = any(o is not r and o[0] - m <= r[2] and r[0] <= o[2] + m and o[1] - m <= r[3] and r[1] <= o[3] + m
                       for o in rects)
        if small and not touching:
            continue
        out.append(r)
    return out


def vectorise(walls: np.ndarray, k: float, prof: dict) -> tuple[list[Wall], dict]:
    """Wall mask (work scale) -> snapped wall rectangles in ORIGINAL pixels."""
    if walls.sum() == 0:
        return [], {"wall_iou": 0.0, "wall_rects": 0}
    dt = cv2.distanceTransform(walls, cv2.DIST_L2, 5)
    tmax = float(np.percentile(2 * dt[dt > 0], 99)) if (dt > 0).any() else 4 * k
    lmin = int(max(3 * k, 2.2 * tmax))
    hpart = cv2.morphologyEx(walls, cv2.MORPH_OPEN, _rect_kernel(lmin, 1))
    vpart = cv2.morphologyEx(walls, cv2.MORPH_OPEN, _rect_kernel(1, lmin))
    rest = walls & (1 - (hpart | vpart))
    tol = max(2, int(round(0.75 * k)))
    rects: list[tuple[float, float, float, float]] = []
    rects += [tuple(map(float, r)) for r in rect_cover(hpart, tol)]
    rects += [(float(y0), float(x0), float(y1), float(x1)) for (x0, y0, x1, y1) in rect_cover(vpart.T.copy(), tol)]
    rects += [tuple(map(float, r)) for r in rect_cover(rest, tol)]
    rects = [r for r in rects if (r[2] - r[0]) * (r[3] - r[1]) >= 0.5 * k * k]
    # thinnest typical wall from the distance-transform ridge (centre line) - not from all pixels,
    # whose distances are mostly near the edge and ~1 px
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 0.5)
    tmin = float(np.percentile(2 * dt[ridge], 10)) if ridge.any() else 4 * k
    rects = snap_rects(rects, max(1.0, min(prof["walls"]["snap_px"] * k, 0.45 * tmin)))
    rects = _merge_contained(rects)
    rects = _drop_slivers(rects, tmin, k)
    rects = _drop_isolated(rects, tmin, k)

    raster = rasterize(rects, walls.shape)
    iou_raw, iou = wall_iou(raster, walls, k)
    out = [Wall(x0 / k, y0 / k, x1 / k, y1 / k) for x0, y0, x1, y1 in rects]
    _classify_thickness(out)
    if prof["walls"].get("normalise_thickness"):
        _normalise_thickness(out)
    return out, {"wall_iou": round(iou, 4), "wall_iou_raw": round(iou_raw, 4), "wall_rects": len(out),
                 "wall_tmax": round(tmax / k, 2)}


def wall_iou(vec: np.ndarray, mask: np.ndarray, k: float, tol_px: float = 1.0) -> tuple[float, float]:
    """(raw IoU, IoU with a 1-original-pixel boundary tolerance). The raw IoU of 4-6 px walls drops
    ~10 % for a single pixel of JPEG edge jitter, so the tolerant score is the one QA gates on: a
    pixel counts as matched when the other mask has a pixel within tol_px."""
    inter = float((vec & mask).sum())
    union = float((vec | mask).sum())
    raw = inter / union if union else 0.0
    r = max(1, int(round(tol_px * k)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    vec_ok = (vec & cv2.dilate(mask, ker)).sum()
    mask_ok = (mask & cv2.dilate(vec, ker)).sum()
    tp = (vec_ok + mask_ok) / 2.0
    fp, fn = vec.sum() - vec_ok, mask.sum() - mask_ok
    tol = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return raw, float(tol)


def _classify_thickness(walls: list[Wall]):
    long_walls = [w for w in walls if max(w.x1 - w.x0, w.y1 - w.y0) >= 2.5 * w.thickness]
    if long_walls:
        med = float(np.median([w.thickness for w in long_walls]))
        long_walls = [w for w in long_walls if w.thickness >= 0.6 * med]
    if len(long_walls) < 2:
        return
    t = np.array([w.thickness for w in long_walls])
    lens = np.array([max(w.x1 - w.x0, w.y1 - w.y0) for w in long_walls])
    if t.max() / max(1e-6, t.min()) < 1.25:
        return
    best, split = -1.0, None
    for c in np.unique(t)[1:]:
        lo, hi = t < c, t >= c
        w0, w1 = lens[lo].sum(), lens[hi].sum()
        m0, m1 = np.average(t[lo], weights=lens[lo]), np.average(t[hi], weights=lens[hi])
        v = w0 * w1 * (m1 - m0) ** 2
        if v > best:
            best, split = v, c
    if split is None:
        return
    floor_t = min(w.thickness for w in long_walls)
    for w in walls:
        if w.thickness < 0.6 * floor_t:
            w.kind = "thin"
        else:
            w.kind = "outer" if w.thickness >= split - 0.25 else "inner"


def _normalise_thickness(walls: list[Wall]):
    for kind in ("outer", "inner"):
        ws = [w for w in walls if w.kind == kind and max(w.x1 - w.x0, w.y1 - w.y0) >= 2 * w.thickness]
        if not ws:
            continue
        med = float(np.median([w.thickness for w in ws]))
        for w in ws:
            if abs(w.thickness - med) > 0.35 * med:
                continue
            if w.orient == "h":
                c = (w.y0 + w.y1) / 2
                w.y0, w.y1 = c - med / 2, c + med / 2
            else:
                c = (w.x0 + w.x1) / 2
                w.x0, w.x1 = c - med / 2, c + med / 2
