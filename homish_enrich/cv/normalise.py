"""S0 Normalise: decode, JPEG denoise, deskew, work-scale copy, OCR-sharpened copies."""

from __future__ import annotations

import math
import warnings

import cv2
import numpy as np


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode the floor-plan image")
    return img


BLOCK = 8          # JPEG block size
EDGE = 16.0        # steps this large are image edges: never smoothed, left out of the grid measurement
PEAK = 1.12        # block-edge mean step vs elsewhere (VectorCraft uses 1.5 for general images; the
                   # 99acres plans measure 1.14-1.39, always at offset 0 in both directions)
FLAT = 6.0         # both sides of a block edge must vary less than this to be smoothed


def block_grid(gray: np.ndarray, axis: int) -> int | None:
    """Offset (0-7) of the 8 x 8 block edges along `axis` (1 = columns, 0 = rows), or None when the image
    shows no block grid. The mean step between neighbouring pixels (edges left out) peaks at one position
    in every eight in a block-coded image (idea: VectorCraft's trace/deblock.rs)."""
    g = gray.astype(np.float32)
    diff = np.abs(np.diff(g, axis=axis))
    diff[diff >= EDGE] = np.nan
    with warnings.catch_warnings():                     # a column of edges only is an all-NaN slice
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.nanmean(diff, axis=0 if axis == 1 else 1)
    if prof.size < 4 * BLOCK:
        return None
    pos = np.arange(prof.size) + 1                      # diff i is the step between pixel i and i+1
    means = np.array([np.nanmean(prof[(pos % BLOCK) == o]) for o in range(BLOCK)])
    best = int(np.nanargmax(means))
    rest = np.nanmean(np.delete(means, best))
    if not np.isfinite(means[best]) or means[best] <= 0:
        return None
    if np.isfinite(rest) and rest <= 0:
        return best                                       # steps only at block edges: the clearest grid
    if not np.isfinite(rest) or means[best] < PEAK * rest:
        return None
    return best


def deblock(img: np.ndarray) -> np.ndarray:
    """Smooth the 8 x 8 block steps of a JPEG away, as ramps over the eight pixels around each block edge,
    where the step is small and both sides are flat (large steps are image edges and are kept) - the same
    treatment as the deblocking filters of ITU-T H.263 Annex J. No grid found: image returned unchanged."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = img.astype(np.float32)
    ramp = (np.arange(BLOCK) + 0.5) / BLOCK                     # 1/16 .. 15/16
    for axis in (1, 0):
        off = block_grid(gray, axis)
        if off is None:
            continue
        a = out if axis == 1 else out.transpose(1, 0, 2)
        gh = gray.astype(np.float32) if axis == 1 else gray.astype(np.float32).T
        W = a.shape[1]
        for c in range(off if off >= 4 else off + BLOCK, W - 4, BLOCK):
            left, right = a[:, c - 4:c, :], a[:, c:c + 4, :]
            step = a[:, c, :] - a[:, c - 1, :]                      # per row, per channel
            gl, gr = gh[:, c - 4:c], gh[:, c:c + 4]
            flat = ((gl.max(1) - gl.min(1)) < FLAT) & ((gr.max(1) - gr.min(1)) < FLAT) & \
                   (np.abs(gh[:, c] - gh[:, c - 1]) < EDGE)
            if not flat.any():
                continue
            s = np.where(flat[:, None], step, 0.0)
            # target: a ramp from the left value to the right value across the 8 pixels
            left += s[:, None, :] * ramp[None, :4, None]
            right += s[:, None, :] * (ramp[None, 4:, None] - 1.0)
        out = a if axis == 1 else a.transpose(1, 0, 2)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def canonical_size(img: np.ndarray, min_long: int = 700, max_long: int = 1000,
                   target: int = 900) -> tuple[np.ndarray, float]:
    """Bring a plan to a canonical size: sources come as 300 px thumbnails and 1200 px scans of the same
    drawing style. Too small -> LANCZOS up to `target`; too large -> AREA down to `target`. Returns
    (image, factor applied)."""
    h, w = img.shape[:2]
    long = max(h, w)
    if min_long <= long <= max_long:
        return img, 1.0
    f = target / float(long)
    interp = cv2.INTER_LANCZOS4 if f > 1 else cv2.INTER_AREA
    out = cv2.resize(img, (int(round(w * f)), int(round(h * f))), interpolation=interp)
    if f > 1:                                   # restore some crispness lost to upsampling
        out = sharpen(out, sigma=1.0, amount=0.5)
    return out, f


def denoise(img: np.ndarray, h: float) -> np.ndarray:
    """Remove JPEG block noise at 1x (fast) without rounding wall corners."""
    if not h or h <= 0:
        return img
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 5, 15)


def deskew_angle(img: np.ndarray, min_deg: float, max_deg: float) -> float:
    """Dominant wall angle from long dark line segments; 0 when the plan is already straight."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 90).astype(np.uint8) * 255
    edges = cv2.Canny(dark, 50, 150)
    min_len = max(20, min(img.shape[:2]) // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=60, minLineLength=min_len, maxLineGap=3)
    if lines is None:
        return 0.0
    angles, weights = [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = (a + 45) % 90 - 45                     # fold to [-45, 45): h and v walls vote together
        angles.append(a)
        weights.append(math.hypot(x2 - x1, y2 - y1))
    angles, weights = np.array(angles), np.array(weights)
    hist, edges_ = np.histogram(angles, bins=180, range=(-45, 45), weights=weights)
    i = int(np.argmax(hist))
    sel = (angles >= edges_[max(0, i - 1)]) & (angles <= edges_[min(len(edges_) - 1, i + 2)])
    a = float(np.average(angles[sel], weights=weights[sel])) if sel.any() else 0.0
    return a if min_deg <= abs(a) <= max_deg else 0.0


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    if not deg:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))


def upscale(img: np.ndarray, k: float, interp=cv2.INTER_CUBIC) -> np.ndarray:
    if k == 1:
        return img.copy()
    return cv2.resize(img, None, fx=k, fy=k, interpolation=interp)


def sharpen(img: np.ndarray, sigma: float = 1.0, amount: float = 0.8) -> np.ndarray:
    """Unsharp mask - used only for OCR inputs (it helps OCR but hurts segmentation)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def ocr_variant(img: np.ndarray, k: float) -> np.ndarray:
    up = upscale(img, k, cv2.INTER_LANCZOS4)
    return sharpen(up, sigma=max(0.8, k / 2), amount=0.7) if k > 1 else up
