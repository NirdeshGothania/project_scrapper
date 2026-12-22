"""
3D floor plans without generative AI (PLAN_3d_floorplan.md).

The 2D OpenCV engine (homish_enrich.cv) measures the plan into a vector scene (walls, door / window gaps,
typed room polygons, furniture icons, px-per-foot). This package extrudes that scene into a 3D model and
renders it, deterministically:

    res = build_3d(scene, cfg)            # or build_3d(scene, cfg_section_dict)
    res.views["axo"], res.views["top"]    # PNG bytes: axonometric dollhouse view, 3D top view
    res.glb                               # glTF 2.0 binary for web viewers (three.js / <model-viewer>)
    res.qa                                # structural checks

No new detection runs: a reviewer's correction to scene.json carries into the 3D output too.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .build import Model, Options, build_model
from .gltf import to_glb, validate_glb
from .raster import RenderOptions, View, render

ENGINE_VERSION = "cv3d-1"

DEFAULTS: dict[str, Any] = {
    "enabled": True, "style_version": "fp3d-2", "views": ["axo", "top"], "glb": True,
    "badge": True, "badge_note": "Illustrative 3D · furniture indicative",
    "wall_height_ft": 10.0, "cut_height_ft": 7.5, "door_head_ft": 7.0, "window_head_ft": 7.0, "sill_ft": 2.5,
    "kitchen_sill_ft": 3.5, "wet_sill_ft": 4.5, "railing_ft": 3.5, "slab_ft": 0.5,
    "azimuth_deg": -30.0, "elevation_deg": 58.0, "max_long_edge": 1600, "supersample": 2,
    "shadows": True, "ambient_occlusion": True, "outlines": True, "labels": True, "shadow_map": 2048,
    "furniture": True, "door_leaves": True,
}

VIEW_PRESETS = {"top": (0.0, 89.5)}
BADGES = {"axo": "3D VIEW", "top": "3D TOP VIEW"}

# one render holds a few hundred MB of supersampled buffers; plans run in parallel, renders take turns
_RENDER_SLOTS = threading.BoundedSemaphore(2)


@dataclass
class Result3D:
    views: dict[str, bytes]
    sizes: dict[str, tuple[int, int]]
    glb: bytes | None
    model: Model
    qa: dict[str, Any]
    seconds: float
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def engine(self) -> str:
        return ENGINE_VERSION


def settings(cfg) -> dict[str, Any]:
    """[floorplans_3d] of a Config (or a plain dict of those keys), over the defaults."""
    sec = cfg.get("floorplans_3d", cfg) if isinstance(cfg, dict) else {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (sec or {}).items() if k in DEFAULTS})
    return out


def _fonts(cfg) -> tuple[str, str] | None:
    try:
        fp = cfg.floorplans
        return str(cfg.path(fp["info_strip_font"])), str(cfg.path(fp["info_strip_font_regular"]))
    except Exception:                                              # noqa: BLE001 - labels are optional
        return None


def build_3d(scene, cfg=None, fonts: tuple[str, str] | None = None, views: list[str] | None = None) -> Result3D:
    t0 = time.time()
    s = settings(cfg or {})
    opts = Options.from_cfg(s)
    # the exported model has full-height walls; the rendered views cut them (dollhouse) so rooms stay visible
    model_full = build_model(scene, opts)
    cut = min(float(s["cut_height_ft"]), opts.wall_height_ft)
    model_cut = model_full if cut >= opts.wall_height_ft else build_model(scene, opts, wall_height_ft=cut)
    ro = RenderOptions(long_edge=int(s["max_long_edge"]), supersample=int(s["supersample"]), shadows=bool(s["shadows"]),
                       ambient_occlusion=bool(s["ambient_occlusion"]), outlines=bool(s["outlines"]),
                       labels=bool(s["labels"]), shadow_map=int(s["shadow_map"]),
                       fonts=fonts or (_fonts(cfg) if cfg is not None and hasattr(cfg, "path") else None))
    out, sizes, infos = {}, {}, {}
    for name in views or s["views"]:
        az, el = VIEW_PRESETS.get(name, (float(s["azimuth_deg"]), float(s["elevation_deg"])))
        if s["badge"]:
            ro.badge, ro.badge_note = BADGES.get(name, "3D VIEW"), s["badge_note"]
        with _RENDER_SLOTS:
            png, w, h, info = render(model_cut, View(name, az, el), ro)
        out[name], sizes[name], infos[name] = png, (w, h), info
    glb = None
    if s["glb"]:
        glb = to_glb(model_full.nodes, extras={
            "engine": ENGINE_VERSION, "units": "metres", "up": "+Y", "plan_x": "+X", "plan_y": "+Z",
            "px_per_ft": model_full.stats.get("px_per_ft"), "wall_height_ft": opts.wall_height_ft,
            "rooms": model_full.rooms, "labels": [{"lines": l.lines, "anchor": list(l.anchor)} for l in model_full.labels],
        })
    qa = check(model_full, scene, glb)
    return Result3D(out, sizes, glb, model_full, qa, round(time.time() - t0, 2),
                    {"views": infos, "stats": model_full.stats})


def check(model: Model, scene, glb: bytes | None) -> dict[str, Any]:
    """Structural QA of the 3D build (the 2D QA already judged the plan itself)."""
    reasons = []
    groups = {}
    for n in model.nodes:
        groups[n.group] = groups.get(n.group, 0) + n.triangles
    if not groups.get("walls"):
        reasons.append("no_walls")
    floored = {n.extras.get("room_id") for n in model.nodes if n.group == "floors"}
    want = {r.id for r in scene.rooms if r.kind != "drop" and len(r.polygon) >= 3}
    missing = sorted(want - floored)
    if missing:
        reasons.append("rooms_without_floor")
    icons = sum(1 for f in scene.fixtures if f.icon or len(f.outline) >= 3)
    if model.stats.get("furniture", 0) < icons and model.stats.get("furniture") is not None:
        reasons.append("furniture_missing")
    glb_info = None
    if glb is not None:
        try:
            glb_info = validate_glb(glb)
        except ValueError as e:
            reasons.append(f"glb_invalid: {e}")
    return {"pass": not reasons, "reasons": reasons, "triangles": groups, "rooms_without_floor": missing,
            "glb": glb_info}


__all__ = ["ENGINE_VERSION", "DEFAULTS", "Result3D", "build_3d", "settings", "check", "build_model", "Options",
           "render", "View", "RenderOptions", "to_glb", "validate_glb"]
