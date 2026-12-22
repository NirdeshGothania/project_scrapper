"""
Builder profiles (plan §5): everything style-specific lives in assets/cv_profiles/<name>.toml.

A profile file overrides DEFAULT_PROFILE section by section; `include = ["_99acres"]` merges shared
files first. Selection: by builder name (`match_builders`), else by palette similarity (EMD on Lab
colour signatures, when a profile has a `palette`), else "generic".
"""

from __future__ import annotations

import copy
import logging
import threading
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("homish_enrich.cv")

# Units: colour thresholds in CIE Lab (L 0-100, a/b -128..127) and OpenCV HSV (H 0-180, S/V 0-255).
# Pixel sizes are at 1x (original image); the pipeline multiplies by the work scale.
DEFAULT_PROFILE: dict[str, Any] = {
    "name": "generic",
    "match_builders": [],
    "palette": [],                         # [[L, a, b, weight], ...] from tools/calibrate_profile.py
    "layers": {
        "wall_L_max": 40, "wall_chroma_max": 25,
        "thin_L_max": 70,                  # thin lines (railings, outlines, door leaves)
        "window_hue": [95, 125], "window_sat_min": 80, "window_val_min": 60,
        "banner_hue": [35, 85], "banner_sat_min": 90,
        "entrance_sat_min": 120,
        "furniture_L_max": 80, "furniture_chroma_min": 12,
        "background_L_min": 93, "background_chroma_max": 8,
        "fringe_px": 1.25,                 # JPEG colour fringe around dark walls, ignored for colour layers
    },
    "normalise": {"denoise_h": 4, "deskew_max_deg": 8.0, "deskew_min_deg": 0.3,
                  "deblock": True},                 # JPEG block-grid smoothing (S0)
    "walls": {
        "min_stroke_px": 2.25,             # opening size: strokes thinner than this are text/lines, not walls
        "auto_stroke": True,               # pick the split from the stroke-width histogram (Otsu)
        "min_wall_area_px": 12.0,
        "snap_px": 1.5,
        "normalise_thickness": True,       # same thickness per class (outer / inner / thin)
        "subpixel": True,                  # wall edges from anti-aliased coverage (S3)
    },
    "openings": {
        "door_min_px": 0.0, "door_max_px": 0.0,   # 0 = derive from wall thickness
        "door_min_x_wall": 2.5, "door_max_x_wall": 12.0,   # 4.5" inner wall -> 0.9 ft .. 4.5 ft
        "window_min_aspect": 2.5, "window_min_area_px": 6.0,
        "arc_min_coverage": 0.55,
        "window_max_x_door": 2.5,          # gaps up to 2.5 x door width are checked for glazing lines
    },
    "rooms": {"min_room_area_px": 150.0, "shaft_max_area_px": 900.0, "thin_line_len_px": 18.0},
    "text": {
        "ocr_scales": [1.0, 2.0, 3.0],
        "min_line_px": 3.0, "max_line_px": 16.0,
        "recover_missing": True,
        "binarised_vote": False,           # extra Sauvola-binarised crop vote per text item
        "noise_conf": 0.6,
    },
    "fixtures": {"pattern_span": 0.6, "min_area_px": 10.0},
    "junk": {
        "caption_keywords": ["TYPE", "LEVEL", "FLOOR", "SALEABLE", "SUPER", "CARPET", "AREA", "SQFT", "SQ.FT",
                             "SQ FT", "SQM", "TOWER", "WING", "BLOCK", "UNIT", "PLAN", "BHK", "BED ROOM"],
        "brand_words": ["99ACRES", "MAGICBRICKS", "NOBROKER", "HOUSING", "WWW", "HTTP", ".COM"],
        "watermark_template": "",          # optional PNG (median-stacked by calibrate_profile.py)
    },
}

_lock = threading.Lock()
_cache: dict[str, dict] = {}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_profile(name: str, profiles_dir: Path) -> dict[str, Any]:
    key = f"{profiles_dir}|{name}"
    with _lock:
        if key in _cache:
            return copy.deepcopy(_cache[key])
    prof = copy.deepcopy(DEFAULT_PROFILE)
    path = profiles_dir / f"{name}.toml"
    if path.exists():
        with open(path, "rb") as f:
            data = tomllib.load(f)
        for inc in data.pop("include", []) or []:
            inc_path = profiles_dir / f"{inc}.toml"
            if inc_path.exists():
                with open(inc_path, "rb") as f:
                    prof = _merge(prof, tomllib.load(f))
        prof = _merge(prof, data)
        prof["name"] = name
        tpl = prof["junk"].get("watermark_template")
        if tpl and not Path(tpl).is_absolute():
            prof["junk"]["watermark_template"] = str(profiles_dir / tpl)
    elif name != "generic":
        log.warning("cv profile %s not found in %s - using generic", name, profiles_dir)
        prof["name"] = "generic"
    with _lock:
        _cache[key] = copy.deepcopy(prof)
    return prof


def list_profiles(profiles_dir: Path) -> list[str]:
    if not profiles_dir.exists():
        return []
    return sorted(p.stem for p in profiles_dir.glob("*.toml") if not p.stem.startswith("_"))


def palette_signature(img_bgr: np.ndarray, k: int = 10) -> list[list[float]]:
    """k-means palette of an image as [[L, a, b, weight], ...] (L 0-100)."""
    import cv2

    small = img_bgr
    if max(img_bgr.shape[:2]) > 400:
        f = 400 / max(img_bgr.shape[:2])
        small = cv2.resize(img_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(7)
    _, lbl, cen = cv2.kmeans(lab, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    return [[float(c[0] * 100 / 255), float(c[1] - 128), float(c[2] - 128), float(wi)] for c, wi in zip(cen, w)]


def palette_distance(p1: list, p2: list) -> float:
    """Earth Mover's Distance between two palettes (Lab units)."""
    import cv2

    def sig(p):
        a = np.array([[q[3], q[0], q[1], q[2]] for q in p], dtype=np.float32)
        a[:, 0] /= max(1e-6, a[:, 0].sum())
        return a
    dist, _, _ = cv2.EMD(sig(p1), sig(p2), cv2.DIST_L2)
    return float(dist)


def select_profile(builder: str | None, img_bgr: np.ndarray | None, profiles_dir: Path,
                   forced: str | None = None, max_palette_distance: float = 12.0) -> dict[str, Any]:
    if forced:
        return load_profile(forced, profiles_dir)
    names = list_profiles(profiles_dir)
    b = (builder or "").lower()
    for n in names:
        prof = load_profile(n, profiles_dir)
        if b and any(m.lower() in b for m in prof.get("match_builders") or []):
            return prof
    if img_bgr is not None:
        best, best_d = None, max_palette_distance
        sig = None
        for n in names:
            prof = load_profile(n, profiles_dir)
            if not prof.get("palette"):
                continue
            sig = sig or palette_signature(img_bgr)
            d = palette_distance(sig, prof["palette"])
            if d < best_d:
                best, best_d = prof, d
        if best:
            log.debug("cv profile %s chosen by palette (EMD %.1f)", best["name"], best_d)
            return best
    return load_profile("generic", profiles_dir)
