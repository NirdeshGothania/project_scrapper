"""Load enrich.config.toml, apply defaults and HOMISH_<SECTION>_<KEY> env overrides."""

from __future__ import annotations

import copy
import json
import os
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict[str, dict[str, Any]] = {
    # Vertex AI is used for the project description only (text_model)
    "gcp": {"project_id": "homish-515119", "location": "global"},
    "models": {"text_model": "gemini-3.8-flash"},
    "rate_limits": {"text_rpm": 60},
    "floorplans": {"prompt_version": "fp-cv5", "concurrency": 3, "max_long_edge": 2048,
                   "min_long_edge": 1200, "ocr_upscale": 2.0, "cache_sources": True,
                   "info_strip": True,
                   "info_strip_font": "assets/fonts/Inter-SemiBold.ttf",
                   "info_strip_font_regular": "assets/fonts/Inter-Regular.ttf",
                   "include_status_in_strip": False, "show_variant_in_strip": False},
    # deterministic OpenCV engine (PLAN_cv_floorplan_redraw.md), used when [floorplans] engine = "cv"
    "cv": {"work_scale": 4, "render_supersample": 3, "fixtures": "icons", "decor": True, "floor_texture": True, "door_swings": "detected",
           "fallback_mode_b": True, "profiles_dir": "assets/cv_profiles", "profile": "", "debug": False,
           "templates": True},
    # 3D floor plans extruded from the 2D engine's scene (PLAN_3d_floorplan.md, homish_enrich/cv3d)
    "floorplans_3d": {"enabled": True, "style_version": "fp3d-2", "views": ["axo", "top"], "glb": True,
                      "badge": True, "badge_note": "Illustrative 3D · furniture indicative",
                      "wall_height_ft": 10.0, "cut_height_ft": 7.5, "door_head_ft": 7.0, "window_head_ft": 7.0,
                      "sill_ft": 2.5, "kitchen_sill_ft": 3.5, "wet_sill_ft": 4.5, "railing_ft": 3.5, "slab_ft": 0.5,
                      "azimuth_deg": -30.0, "elevation_deg": 58.0, "max_long_edge": 1600, "supersample": 2,
                      "shadows": True, "ambient_occlusion": True, "outlines": True, "labels": True,
                      "shadow_map": 2048, "furniture": True, "door_leaves": True, "info_strip": True},
    "qa_cv": {"min_text_conf": 0.55, "dim_scale_tolerance": 0.12, "min_wall_iou": 0.90, "max_chamfer_px": 1.0,
              "max_unexplained_ink": 0.03, "max_unknown_share": 0.25, "round_trip_min": 0.9},
    "qa": {"min_dim_recall": 0.8, "min_label_recall": 0.8, "max_new_dims": 1,
           "min_dims_for_text_check": 3, "area_tolerance": 0.01},
    "watermark": {"logo_path": "assets/homish_logo.png", "corner_width_pct": 0.18, "corner_opacity": 0.85,
                  "center_width_pct": 0.45, "center_opacity": 0.08, "margin_pct": 0.03},
    "description": {"enabled": True, "prompt_version": "desc-v1", "temperature": 0.4, "min_words": 100,
                    "max_words": 180, "max_attempts": 2, "include_prices": True},
    "pipeline": {"workers": 2, "download_workers": 4, "zip": True},
}


class Config(dict):
    """dict of sections with attribute access: cfg.gcp['project_id'] / cfg['gcp']['project_id']."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(item) from e

    def path(self, value: str) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(value)
        return p if p.is_absolute() else ROOT / p


def _coerce(raw: str, like: Any) -> Any:
    if isinstance(like, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(like, int):
        return int(raw)
    if isinstance(like, float):
        return float(raw)
    if isinstance(like, list):
        return json.loads(raw) if raw.strip().startswith("[") else [x.strip() for x in raw.split(",")]
    return raw


def load_config(path: str | Path | None = None) -> Config:
    cfg = copy.deepcopy(DEFAULTS)
    path = Path(path) if path else ROOT / "enrich.config.toml"
    user: dict = {}
    if path.exists():
        with open(path, "rb") as f:
            user = tomllib.load(f)
        for section, values in user.items():
            cfg.setdefault(section, {}).update(values or {})
    for section, values in cfg.items():
        for key, val in list(values.items()):
            env = os.environ.get(f"HOMISH_{section}_{key}".upper())
            if env is not None:
                values[key] = _coerce(env, val)
    return Config(cfg)
