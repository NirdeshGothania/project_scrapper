"""
S2 Remove junk: plan bounding box, side banner, caption block, the 99acres watermark, logos.

In mode A (vector rebuild) junk simply isn't drawn: floors are re-filled flat and only extracted
elements are rendered. The masks here feed the QA "unexplained ink" metric, the raster fallback
(mode B) and the 02_cleaned.png debug image.
"""

from __future__ import annotations

import cv2
import numpy as np

from .scene import Wall


def plan_bbox(walls: list[Wall], shape1x: tuple[int, int], margin_pct: float = 0.05) -> list[float] | None:
    """Bounding box of the main wall structure (+ a margin for balconies / outside labels)."""
    if not walls:
        return None
    areas = np.array([(w.x1 - w.x0) * (w.y1 - w.y0) for w in walls])
    keep = [w for w, a in zip(walls, areas) if a >= 0.002 * areas.sum()]
    x0 = min(w.x0 for w in keep)
    y0 = min(w.y0 for w in keep)
    x1 = max(w.x1 for w in keep)
    y1 = max(w.y1 for w in keep)
    m = margin_pct * max(x1 - x0, y1 - y0)
    H, W = shape1x
    return [max(0.0, x0 - m), max(0.0, y0 - m), min(float(W), x1 + m), min(float(H), y1 + m)]


def banner_boxes(banner: np.ndarray, k: float, min_fill: float = 0.6) -> list[list[float]]:
    """Large, rectangle-like coloured blocks near the image edge (e.g. the green "2 BED ROOM" banner)."""
    H, W = banner.shape
    closed = cv2.morphologyEx(banner, cv2.MORPH_CLOSE, np.ones((int(3 * k) | 1,) * 2, np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.004 * H * W:
            continue
        fill = a / float(w * h)
        near_edge = min(x, y, W - (x + w), H - (y + h)) < 0.08 * max(H, W)
        if fill >= min_fill and near_edge:
            out.append([x / k, y / k, (x + w) / k, (y + h) / k])
    return out


def watermark_mask(img1x: np.ndarray, template_path: str, min_score: float = 0.45) -> np.ndarray | None:
    """Locate a known watermark (template matching over a few scales); returns its mask at 1x."""
    if not template_path:
        return None
    tpl = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        return None
    gray = cv2.cvtColor(img1x, cv2.COLOR_BGR2GRAY)
    best = None
    for s in (0.8, 0.9, 1.0, 1.1, 1.25):
        t = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if t.shape[0] >= gray.shape[0] or t.shape[1] >= gray.shape[1]:
            continue
        r = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if best is None or mx > best[0]:
            best = (mx, loc, t)
    if best is None or best[0] < min_score:
        return None
    _, (x, y), t = best
    m = np.zeros(gray.shape, np.uint8)
    m[y:y + t.shape[0], x:x + t.shape[1]] = (t < 245).astype(np.uint8)
    return m


def remove_watermark_alpha(img1x: np.ndarray, mask: np.ndarray, colour=(200, 200, 200)) -> np.ndarray:
    """Invert a uniform-colour alpha blend inside `mask` (alpha estimated by least squares), then
    inpaint what is left - the same maths as tools/make_style_reference.unwatermark."""
    out = img1x.astype(np.float32)
    sel = mask > 0
    if not sel.any():
        return img1x
    c = np.array(colour, np.float32)
    px = out[sel]
    # observed = (1 - a) * under + a * c, with under ~ white on floors -> a = (255 - obs) / (255 - c)
    a = np.clip(np.median((255.0 - px) / np.maximum(1.0, 255.0 - c), axis=1), 0, 0.9)[:, None]
    under = (px - a * c) / np.maximum(1e-3, 1 - a)
    out[sel] = np.clip(under, 0, 255)
    res = out.astype(np.uint8)
    return cv2.inpaint(res, (mask > 0).astype(np.uint8) * 255, 2, cv2.INPAINT_TELEA)


def cleaned_image(img1x: np.ndarray, junk_boxes: list[list[float]], wm: np.ndarray | None) -> np.ndarray:
    """Debug / mode B: the original with junk painted out."""
    out = img1x.copy()
    if wm is not None:
        out = remove_watermark_alpha(out, wm)
    m = np.zeros(out.shape[:2], np.uint8)
    for b in junk_boxes:
        cv2.rectangle(m, (int(b[0]) - 1, int(b[1]) - 1), (int(b[2]) + 1, int(b[3]) + 1), 255, -1)
    if m.any():
        out[m > 0] = 255
    return out
