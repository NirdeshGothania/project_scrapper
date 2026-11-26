"""S0 Normalise: decode, JPEG denoise, deskew, work-scale copy, OCR-sharpened copies."""

from __future__ import annotations

import math

import cv2
import numpy as np


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode the floor-plan image")
    return img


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
