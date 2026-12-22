"""
Procedural floor finishes: oak planks (staggered joints), 600 / 300 mm tiles, deck boards.

One function per finish returns a brightness factor for points (u, v) in metres in the finish's own frame
(u along the boards). Every finish is periodic (PERIOD), so the same function

  * shades the CPU render per pixel (with `px` = the pixel size in metres: joints thinner than a pixel are
    drawn one pixel wide at reduced strength, so they neither alias nor vanish), and
  * bakes the repeating glTF texture (texture()), whose UVs are (u, v) / PERIOD.
"""

from __future__ import annotations

import numpy as np


def _hash(i, j):
    x = np.sin(np.asarray(i, np.float64) * 12.9898 + np.asarray(j, np.float64) * 78.233) * 43758.5453
    return (x - np.floor(x)).astype(np.float32)


def _line(dist, width, px):
    """Coverage of a line of `width` metres at a point `dist` metres from its centre, for pixel size px."""
    w = np.maximum(width, px)
    return np.where(dist <= w / 2, np.minimum(1.0, width / np.maximum(px, 1e-9)) ** 0.5, 0.0).astype(np.float32)


def _joint_dist(x, period):
    f = np.mod(x, period)
    return np.minimum(f, period - f)


def planks(u, v, px=0.0):
    bw, bl, rows, cols = 0.15, 1.2, 8, 2
    row = np.floor(v / bw)
    r = np.mod(row, rows)
    uu = u + _hash(r, 1.0) * bl
    col = np.mod(np.floor(uu / bl), cols)
    t = 1.0 + 0.14 * (_hash(r, col + 3.0) - 0.5)
    t *= 1.0 + 0.025 * np.sin(uu * (2 * np.pi * 9 / bl) + _hash(r, col) * 6.0)      # grain, periodic per board
    joint = np.maximum(_line(_joint_dist(v, bw), 0.0025, px), _line(_joint_dist(uu, bl), 0.0025, px))
    return (t * (1.0 - 0.28 * joint)).astype(np.float32)


def _tiles(u, v, s, px, grout=0.003):
    i, j = np.mod(np.floor(u / s), 4), np.mod(np.floor(v / s), 4)
    t = 1.0 + 0.05 * (_hash(i, j + 7.0) - 0.5)
    joint = np.maximum(_line(_joint_dist(u, s), grout, px), _line(_joint_dist(v, s), grout, px))
    return (t * (1.0 - 0.16 * joint)).astype(np.float32)


def tiles600(u, v, px=0.0):
    return _tiles(u, v, 0.6, px)


def tiles300(u, v, px=0.0):
    return _tiles(u, v, 0.3, px, 0.0025)


def deck(u, v, px=0.0):
    bw, bl, rows = 0.14, 2.4, 8
    row = np.floor(v / bw)
    r = np.mod(row, rows)
    uu = u + _hash(r, 2.0) * bl
    t = 1.0 + 0.16 * (_hash(r, 5.0) - 0.5)
    gap = np.maximum(_line(_joint_dist(v, bw), 0.006, px), _line(_joint_dist(uu, bl), 0.003, px))
    return (t * (1.0 - 0.45 * gap)).astype(np.float32)


PATTERNS = {"planks": planks, "tiles600": tiles600, "tiles300": tiles300, "deck": deck}
PERIOD = {"planks": (2.4, 1.2), "tiles600": (2.4, 2.4), "tiles300": (1.2, 1.2), "deck": (2.4, 1.12)}


def frame_uv(X, Z, pattern: dict):
    """World (X, Z) -> the finish's (u, v): set out from the room corner, boards along `angle` (0 = along X)."""
    ox, oz = pattern.get("origin") or (0.0, 0.0)
    x, z = X - ox, Z - oz
    if int(pattern.get("angle", 0)) % 180 == 90:
        return z, x
    return x, z


def texture(kind: str, color, size: int = 512) -> np.ndarray:
    """One period of a finish as an RGB uint8 image (sRGB, the colour already applied), for glTF."""
    pu, pv = PERIOD[kind]
    u = (np.arange(size) + 0.5) / size * pu
    v = (np.arange(size) + 0.5) / size * pv
    U, V = np.meshgrid(u, v)
    t = PATTERNS[kind](U, V, px=pu / size)
    img = np.clip(np.asarray(color, np.float32)[None, None, :] * t[..., None], 0, 255)
    return img.astype(np.uint8)
