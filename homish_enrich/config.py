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
    "gcp": {"project_id": "homish-515119", "location": "global", "bucket": "homish-media",
            "public_base_url": "https://storage.googleapis.com/homish-media", "object_prefix": "projects"},
    "models": {"image_models": ["gemini-3-pro-image", "gemini-3.1-flash-image", "gemini-2.5-flash-image"],
               "text_model": "gemini-3.8-flash"},
    "rate_limits": {"image_rpm": 10, "text_rpm": 60},
    "floorplans": {"engine": "vertex", "prompt_version": "fp-v2", "max_attempts": 3, "concurrency": 3, "max_long_edge": 2048,
                   "min_long_edge": 1200, "temperature": 0.2, "response_modalities": ["IMAGE"],
                   "style_reference": True, "style_reference_dir": "assets/floorplan_style",
                   "extract_spec": True, "ocr_upscale": 2.0, "cache_sources": True,
                   "keep_published_prompt_versions": ["fp-v1"],
                   "keep_published_models": ["gemini-3-pro-image", "gemini-3.1-flash-image"],
                   "info_strip": True,
                   "info_strip_font": "assets/fonts/Inter-SemiBold.ttf",
                   "info_strip_font_regular": "assets/fonts/Inter-Regular.ttf",
                   "include_status_in_strip": False, "show_variant_in_strip": False},
    # deterministic OpenCV engine (PLAN_cv_floorplan_redraw.md), used when [floorplans] engine = "cv"
    "cv": {"work_scale": 4, "render_supersample": 3, "fixtures": "icons", "decor": True, "floor_texture": True, "door_swings": "detected",
           "fallback_mode_b": True, "profiles_dir": "assets/cv_profiles", "profile": "", "debug": False,
           "publish_svg": True, "publish_dxf": False, "templates": True},
    "qa_cv": {"min_text_conf": 0.55, "dim_scale_tolerance": 0.12, "min_wall_iou": 0.90, "max_chamfer_px": 1.0,
              "max_unexplained_ink": 0.03, "max_unknown_share": 0.25, "round_trip_min": 0.9},
    "qa": {"min_dim_recall": 0.8, "min_label_recall": 0.8, "max_new_dims": 1,
           "min_dims_for_text_check": 3, "area_tolerance": 0.01},
    "watermark": {"logo_path": "assets/homish_logo.png", "corner_width_pct": 0.18, "corner_opacity": 0.85,
                  "center_width_pct": 0.45, "center_opacity": 0.08, "margin_pct": 0.03},
    "description": {"prompt_version": "desc-v1", "temperature": 0.4, "min_words": 100, "max_words": 180,
                    "max_attempts": 2, "include_prices": True},
}


class Config(dict):
    """dict of sections with attribute access: cfg.gcp['bucket'] / cfg['gcp']['bucket']."""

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
    # older configs used a single `image_model`; it becomes the head of the model chain
    legacy = cfg["models"].pop("image_model", None)
    if legacy and "image_models" not in (user.get("models") or {}):
        cfg["models"]["image_models"] = [legacy]
    for section, values in cfg.items():
        for key, val in list(values.items()):
            env = os.environ.get(f"HOMISH_{section}_{key}".upper())
            if env is not None:
                values[key] = _coerce(env, val)
    # keep the public URL in sync when only the bucket was changed
    if cfg["gcp"]["public_base_url"].rstrip("/").endswith("/homish-media") and cfg["gcp"]["bucket"] != "homish-media":
        cfg["gcp"]["public_base_url"] = f"https://storage.googleapis.com/{cfg['gcp']['bucket']}"
    if isinstance(cfg["models"]["image_models"], str):
        cfg["models"]["image_models"] = [cfg["models"]["image_models"]]
    if not cfg["models"]["image_models"]:
        raise ValueError("[models] image_models must list at least one model")
    return Config(cfg)
