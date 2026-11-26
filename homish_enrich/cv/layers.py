"""
S1 Colour layers: semantic segmentation without a model.

Every pixel of the work-scale image is put into a layer by Lab / HSV rules from the builder
profile (dark ink, windows, banner, entrance marker, furniture colour, background ...). The share
of pixels no rule explains is reported: a large `unknown` share means the drawing style is unfamiliar.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Layers:
    k: float                     # work scale (layers are k x the original size)
    L: np.ndarray                # Lab lightness 0-100 (float32)
    chroma: np.ndarray
    a: np.ndarray
    b: np.ndarray
    dark: np.ndarray             # uint8 0/1: wall + text ink candidates
    thin: np.ndarray             # medium-dark ink (thin lines, outlines, door leaves)
    window: np.ndarray
    banner: np.ndarray
    entrance: np.ndarray
    furniture: np.ndarray        # furniture fill colours
    background: np.ndarray
    unknown_share: float


def _clean(mask: np.ndarray, open_px: int, min_area: float) -> np.ndarray:
    if open_px > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_px, open_px)))
    if min_area > 0:
        n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros(n, np.uint8)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
        mask = keep[lbl]
    return mask


def split_layers(work: np.ndarray, k: float, prof: dict) -> Layers:
    c = prof["layers"]
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    chroma = np.hypot(a, b)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    dark = ((L < c["wall_L_max"]) & (chroma < c["wall_chroma_max"])).astype(np.uint8)
    thin = ((L < c["thin_L_max"]) & (chroma < c["wall_chroma_max"] + 10)).astype(np.uint8)

    # JPEG colour fringing hugs dark strokes: colour layers ignore a thin band around them
    fr = max(1, int(round(c["fringe_px"] * k)))
    near_dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fr + 1, 2 * fr + 1)))
    colour_ok = near_dark == 0
    area1 = k * k                                    # one original pixel at work scale

    wh = c["window_hue"]
    window = ((H >= wh[0]) & (H <= wh[1]) & (S >= c["window_sat_min"]) & (V >= c["window_val_min"])).astype(np.uint8)
    window = _clean(window, max(1, int(k * 0.5)), 4 * area1)

    bh = c["banner_hue"]
    banner = ((H >= bh[0]) & (H <= bh[1]) & (S >= c["banner_sat_min"]) & colour_ok).astype(np.uint8)
    banner = _clean(banner, max(1, int(k)), 30 * area1)

    entrance = (((H <= 10) | (H >= 170)) & (S >= c["entrance_sat_min"]) & (V > 80) & colour_ok).astype(np.uint8)
    entrance = _clean(entrance, max(1, int(k)), 12 * area1)

    furniture = ((L < c["furniture_L_max"]) & (chroma >= c["furniture_chroma_min"]) & colour_ok
                 & (window == 0) & (banner == 0) & (entrance == 0)).astype(np.uint8)
    background = ((L >= c["background_L_min"]) & (chroma <= c["background_chroma_max"])).astype(np.uint8)

    light = (L >= 72) & (chroma < 30)                # floors, tiles, hatching, watermark
    known = (dark | thin | window | banner | entrance | furniture | background).astype(bool) | light | ~colour_ok
    unknown_share = float(1.0 - known.mean())
    return Layers(k=k, L=L, chroma=chroma, a=a, b=b, dark=dark, thin=thin, window=window, banner=banner,
                  entrance=entrance, furniture=furniture, background=background, unknown_share=unknown_share)


def layer_overlay(lay: Layers, walls: np.ndarray | None = None) -> np.ndarray:
    """Debug image: every pixel coloured by its layer."""
    h, w = lay.L.shape
    vis = np.full((h, w, 3), 255, np.uint8)
    vis[lay.thin > 0] = (190, 190, 190)
    vis[lay.furniture > 0] = (200, 160, 220)
    vis[lay.dark > 0] = (120, 120, 120)
    if walls is not None:
        vis[walls > 0] = (0, 0, 0)
    vis[lay.window > 0] = (255, 120, 0)
    vis[lay.banner > 0] = (0, 200, 0)
    vis[lay.entrance > 0] = (0, 0, 255)
    return vis
