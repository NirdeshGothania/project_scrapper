"""
Builder symbol templates: find the builder's own furniture symbols (WC, basin, hob, sink, dining chair,
dining set ...) by template matching, so the library icon goes exactly where the original draws it, with
the right orientation.

A builder draws the same symbols on every plan. One exemplar of each, cut from one plan
(tools/harvest_templates.py), is matched on the others:

  * both images become an "ink" image: inverted grey with the local background removed (white
    top-hat), so floor tints, tiles and stripes don't dominate the correlation;
  * normalised cross-correlation (cv2.matchTemplate, TM_CCOEFF_NORMED) over 4 rotations (+ the mirror
    images for asymmetric symbols) and 3 scales around the plan's own px/ft;
  * the search is limited to rooms of the right type (WCs in toilets, hobs in kitchens ...);
  * non-maximum suppression keeps the best, non-overlapping hits - across symbols too (a WC and a basin
    can't stand in the same place).
The rotation that matched tells which wall the symbol backs onto (template metadata "back").

Templates live in assets/cv_profiles/templates/<profile>/ with templates.json:
  [{"file": "wc.png", "icon": "wc", "back": "bottom", "ppf": 11.709, "rooms": ["toilet"],
    "threshold": 0.6, "mirror": false}]
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("homish_enrich.cv")

# sides in counter-clockwise order: np.rot90 (k=1) turns a template's bottom edge into its right edge
_CCW = ["top", "left", "bottom", "right"]

# shape check thresholds after the correlation peak (see stroke_stats)
MIN_CONTRAST = 0.25
MIN_COVER = 0.5
# a further hit of an icon already found in the room must reach this share of the first one's score
SECOND_RATIO = 0.85
# symbols whose second copy in a room must stand beside the first, on the same wall (a double vanity);
# side tables flank a bed, so they are not in it
TWINS = {"basin", "vanity"}
# the least distance (feet, centre to centre) between two copies of a symbol in a room
APART_FT = {"side_table": 3.0}


@dataclass
class Template:
    name: str
    icon: str
    image: np.ndarray            # ink image (float32)
    back: str
    ppf: float
    rooms: list[str]
    threshold: float = 0.6
    mirror: bool = False
    params: dict = field(default_factory=dict)
    max_per_room: int = 0                     # 0 = no limit; a kitchen has one hob, a toilet one WC
    min_cover: float = 0.0                    # stroke coverage needed (0 = MIN_COVER); a big symbol like a
                                              # bed, whose outline any rectangle half-matches, asks more


@dataclass
class Hit:
    icon: str
    template: str
    x0: float                    # ORIGINAL pixels
    y0: float
    x1: float
    y1: float
    back: str                    # the side that stands against the wall
    score: float
    params: dict = field(default_factory=dict)
    region: int = -1                          # index of the searched box it was found in

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def along(self) -> float:
        """Size along the wall it backs onto."""
        return (self.x1 - self.x0) if self.back in ("top", "bottom") else (self.y1 - self.y0)

    @property
    def depth(self) -> float:
        return (self.y1 - self.y0) if self.back in ("top", "bottom") else (self.x1 - self.x0)


def ink(gray: np.ndarray, radius: float = 6.0) -> np.ndarray:
    """Inverted grey minus its local background (white top-hat), lightly blurred, as float32."""
    inv = 255 - gray
    r = max(3, int(round(radius)) | 1)
    bg = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    return cv2.GaussianBlur(cv2.subtract(inv, bg), (0, 0), 0.8).astype(np.float32)


_lock = threading.Lock()
_cache: dict[str, list[Template]] = {}


def load(folder: Path) -> list[Template]:
    key = str(folder)
    with _lock:
        if key in _cache:
            return _cache[key]
    out: list[Template] = []
    meta = folder / "templates.json"
    if meta.exists():
        for t in json.loads(meta.read_text(encoding="utf-8")):
            g = cv2.imread(str(folder / t["file"]), cv2.IMREAD_GRAYSCALE)
            if g is None:
                log.warning("template %s missing in %s", t["file"], folder)
                continue
            out.append(Template(name=Path(t["file"]).stem, icon=t["icon"], image=ink(g), back=t["back"],
                                ppf=float(t["ppf"]), rooms=list(t.get("rooms") or []),
                                threshold=float(t.get("threshold", 0.6)), mirror=bool(t.get("mirror", False)),
                                params=dict(t.get("params") or {}), max_per_room=int(t.get("max", 0)),
                                min_cover=float(t.get("min_cover", 0.0))))
    with _lock:
        _cache[key] = out
    return out


def variants(t: Template):
    """(image, back side) for every rotation, and for the mirror images when asked for."""
    base = [(t.image, t.back)]
    if t.mirror:
        base.append((cv2.flip(t.image, 1), {"left": "right", "right": "left"}.get(t.back, t.back)))
    out = []
    for img, back in base:
        for k in range(4):
            out.append((np.ascontiguousarray(np.rot90(img, k)), _CCW[(_CCW.index(back) + k) % 4]))
    return out


def stroke_stats(patch: np.ndarray, tpl: np.ndarray, reach: int = 2) -> tuple[float, float]:
    """(contrast, coverage) of a candidate. Correlation also peaks where only part of a symbol lines up:
    a door-swing arc matches one side of a basin, the letters of a label match a WC's outline.
      contrast: the patch's strongest ink (99th percentile) over the template's strongest ink;
      coverage: the share of the template's strokes with image ink within `reach` px, image ink measured
                against the patch's own contrast (so a faint, blurred symbol still counts)."""
    if patch.shape != tpl.shape:
        return 0.0, 0.0
    tmax = float(tpl.max())
    if tmax <= 0:
        return 0.0, 0.0
    p99 = float(np.percentile(patch, 99))
    tb = tpl > 0.4 * tmax
    n = int(tb.sum())
    if n == 0:
        return 0.0, 0.0
    ib = (patch > max(8.0, 0.4 * p99)).astype(np.uint8)
    near = cv2.dilate(ib, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    return p99 / tmax, float((tb & near).sum()) / n


def strokes_present(patch: np.ndarray, tpl: np.ndarray, min_contrast: float = 0.4,
                    min_cover: float = 0.6) -> bool:
    contrast, cover = stroke_stats(patch, tpl)
    return contrast >= min_contrast and cover >= min_cover


def match(gray1x: np.ndarray, regions: dict[str, list[tuple[float, float, float, float]]],
          templates: list[Template], ppf: float, scales=(0.9, 1.0, 1.1)) -> list[Hit]:
    """regions: room type -> boxes (x0, y0, x1, y1, ORIGINAL px) to search in."""
    if not templates or ppf <= 0:
        return []
    H, W = gray1x.shape
    full = ink(gray1x)
    hits: list[Hit] = []
    all_boxes = [b for bs in regions.values() for b in bs]
    for t in templates:
        boxes = [b for rt in t.rooms for b in regions.get(rt, [])]
        if not boxes:
            continue
        for img, back in variants(t):
            for s in scales:
                f = s * ppf / t.ppf
                tpl = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
                th, tw = tpl.shape
                if th < 5 or tw < 5 or float(tpl.std()) < 1e-3:
                    continue
                for x0, y0, x1, y1 in boxes:
                    # half a foot of slack: a symbol stands flush with the wall, and the room outline is
                    # traced on the wall's inner face, a pixel or two inside the symbol's edge
                    pad = max(2, int(round(0.5 * ppf)))
                    a, b = max(0, int(y0) - pad), min(H, int(np.ceil(y1)) + pad)
                    c, d = max(0, int(x0) - pad), min(W, int(np.ceil(x1)) + pad)
                    roi = full[a:b, c:d]
                    if roi.shape[0] < th or roi.shape[1] < tw:
                        continue
                    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                    # local maxima above the threshold only (a peak is surrounded by its own slope)
                    peaks = (res >= t.threshold) & (res >= cv2.dilate(res, np.ones((3, 3), np.uint8)))
                    for yy, xx in zip(*np.nonzero(peaks)):
                        contrast, cover = stroke_stats(roi[yy:yy + th, xx:xx + tw], tpl)
                        if contrast < MIN_CONTRAST or cover < max(MIN_COVER, t.min_cover):
                            continue
                        hits.append(Hit(icon=t.icon, template=t.name, x0=float(c + xx), y0=float(a + yy),
                                        x1=float(c + xx + tw), y1=float(a + yy + th), back=back,
                                        score=float(res[yy, xx]),
                                        params={**t.params, "cover": round(cover, 2), "contrast": round(contrast, 2)},
                                        region=all_boxes.index((x0, y0, x1, y1))))
    limits: dict[str, int] = {}                          # an icon's cap: the largest any of its templates sets
    for t in templates:
        if t.max_per_room:
            limits[t.icon] = max(limits.get(t.icon, 0), t.max_per_room)
    kept, count, top = [], {}, {}
    for h in nms(hits):                                  # best first: the per-room limit keeps the strongest
        key = (h.icon, h.region)
        lim = limits.get(h.icon, 0)
        if lim and count.get(key, 0) >= lim:
            continue
        # a second one of the same symbol in a room (twin basins) is drawn the same way, so it matches about
        # as well as the first; a much weaker one is something else (a window frame, a counter corner)
        if key in top:
            first = top[key]
            if h.score < SECOND_RATIO * first.score or (h.icon in TWINS and not _side_by_side(first, h, ppf)):
                continue
            # the two side tables flank a bed: a "second" one right beside the first is the same table
            # (or the bed's pillows)
            apart = APART_FT.get(h.icon, 0.0)
            if apart and any(k.icon == h.icon and k.region == h.region
                             and abs(k.cx - h.cx) + abs(k.cy - h.cy) < apart * ppf for k in kept):
                continue
        top.setdefault(key, h)
        count[key] = count.get(key, 0) + 1
        kept.append(h)
    return kept


def _side_by_side(a: Hit, b: Hit, ppf: float) -> bool:
    """Twins (two basins on a double vanity) stand against the same wall, in line,
    within a few feet of each other."""
    if a.back != b.back:
        return False
    if a.back in ("top", "bottom"):
        along, perp = abs(a.cx - b.cx), abs((a.y0 if a.back == "top" else a.y1) - (b.y0 if b.back == "top" else b.y1))
    else:
        along, perp = abs(a.cy - b.cy), abs((a.x0 if a.back == "left" else a.x1) - (b.x0 if b.back == "left" else b.x1))
    return perp <= 1.0 * ppf and along <= 5.0 * ppf


def _overlap(a: Hit, b: Hit) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    small = min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0))
    return ix * iy / small if small > 0 else 0.0


def nms(hits: list[Hit], overlap: float = 0.3) -> list[Hit]:
    kept: list[Hit] = []
    for h in sorted(hits, key=lambda h: -h.score):
        if all(_overlap(h, k) <= overlap for k in kept):
            kept.append(h)
    return kept
