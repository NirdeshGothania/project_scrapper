"""
S12 Deterministic QA (replaces the Gemini vision review). Every check is computed, nothing judged.

  text confidence     every label / dimension read with enough agreement + a valid parse
  dimension geometry  every dimensioned room within tolerance of the plan scale
  round-trip OCR      the rendered PNG reads back as the scene text (catches font / fit bugs)
  wall fidelity       IoU + chamfer distance of the vector walls vs the original wall mask
  coverage            share of the original's dark ink no scene element explains
  topology            rooms have labels, labels sit in rooms
  plan details        bedrooms / toilets / extras from the labels vs the listing (plan_context)
  branding            no foreign brand words in the scene text
"""

from __future__ import annotations

import io
import re
from typing import Any

import cv2
import numpy as np

from .scene import Scene
from .text import lev, ocr_full


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper().replace("×", "X"))


def round_trip(png: bytes, scene: Scene) -> dict[str, Any]:
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if max(img.shape[:2]) > 1400:                    # rendered text is large: a smaller copy reads as well, faster
        f = 1400 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    reads = ocr_full(img)
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if any(t.vertical for t in scene.texts):
        reads += ocr_full(rotated)
    tokens = [_norm(t) for _, t, _ in reads if _norm(t)]
    joined = "|".join(tokens)
    expected, found, missing = 0, 0, []
    for t in scene.texts:
        for s in (t.label, t.dim):
            if not s:
                continue
            e = _norm(s)
            if not e:
                continue
            expected += 1
            ok = e in joined or any(lev(e, tok) <= max(1, len(e) // 8) for tok in tokens)
            if not ok:
                # split across two OCR boxes ("MASTER BED" + "RM.")
                ok = any(e.startswith(a) and e[len(a):] in tokens for a in tokens if a and len(a) < len(e))
            found += ok
            if not ok:
                missing.append(s)
    return {"expected": expected, "found": found, "recall": (found / expected) if expected else 1.0,
            "missing": missing}


def chamfer(scene: Scene, wall_mask: np.ndarray, k: float) -> float:
    """Mean distance (original px) from the vector wall outline to the original wall outline."""
    from .walls import rasterize

    if wall_mask is None or not scene.walls:
        return 0.0
    vec = rasterize(scene.walls, wall_mask.shape, scale=k)
    e_vec = cv2.Canny(vec * 255, 50, 150) > 0
    e_org = cv2.Canny(wall_mask * 255, 50, 150)
    if not e_vec.any() or not e_org.any():
        return 0.0
    dt = cv2.distanceTransform((e_org == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dt[e_vec].mean() / k)


def evaluate(scene: Scene, ctx: dict, cfg, png: bytes | None, *, wall_mask=None, dark=None, explained=None,
             k: float = 4.0, brands: list[str] | None = None, unknown_share: float = 0.0) -> dict[str, Any]:
    q = cfg.qa_cv
    reasons: list[str] = []
    source: list[str] = []
    m: dict[str, Any] = dict(scene.metrics)
    trusted = scene.reviewed

    # ---- text confidence + dimension geometry
    low, geo, amb = [], [], []
    for t in scene.texts:
        if t.verified or trusted:
            continue
        if t.label and t.label_conf < q["min_text_conf"]:
            low.append(t.label)
        if t.dim and t.dim_conf < q["min_text_conf"]:
            low.append(t.dim)
        if "dimension_geometry_mismatch" in t.flags:
            geo.append(f"{t.label or '?'} {t.dim}")
        if "ambiguous_dimension" in t.flags:
            amb.append(f"{t.label or '?'} {t.dim} (or {', '.join(t.dim_alternatives[:2])})")
    unread = [t for t in scene.texts if not (t.label or t.dim)]
    if low:
        reasons.append(f"text read with low confidence: {', '.join(low[:6])}")
    if geo:
        reasons.append(f"dimension disagrees with the drawn room: {', '.join(geo[:4])}")
    if amb:
        reasons.append(f"dimension reading is ambiguous: {'; '.join(amb[:3])}")
    m["text_low_conf"], m["dims_geometry_mismatch"], m["dims_ambiguous"] = len(low), len(geo), len(amb)

    # ---- round trip
    if png is not None and q.get("round_trip_min", 0) > 0:
        rt = round_trip(png, scene)
        m["round_trip"] = round(rt["recall"], 3)
        if rt["recall"] < q["round_trip_min"]:
            reasons.append(f"rendered text does not read back: {', '.join(rt['missing'][:5])}")

    # ---- walls
    if scene.mode == "vector":
        iou = m.get("wall_iou", 0.0)
        if iou < q["min_wall_iou"]:
            reasons.append(f"walls do not match the original (IoU {iou:.2f} < {q['min_wall_iou']})")
        if wall_mask is not None:
            ch = chamfer(scene, wall_mask, k)
            m["wall_chamfer_px"] = round(ch, 3)
            if ch > q["max_chamfer_px"]:
                reasons.append(f"wall outline off by {ch:.2f}px on average")
    if not scene.walls:
        reasons.append("no walls found")

    # ---- coverage
    if dark is not None and explained is not None and dark.sum() > 0:
        unexplained = float((dark & (1 - explained)).sum()) / float(dark.sum())
        m["unexplained_ink"] = round(unexplained, 4)
        if unexplained > q["max_unexplained_ink"]:
            reasons.append(f"{unexplained:.1%} of the drawing's ink is not explained by the redraw")
    m["unknown_share"] = round(unknown_share, 4)
    if unknown_share > q.get("max_unknown_share", 1.0):
        reasons.append(f"unfamiliar drawing style ({unknown_share:.0%} of pixels match no layer)")

    # ---- topology
    unlabelled = [r for r in scene.rooms if r.kind == "unlabelled"]
    stray = [t.label for t in scene.texts if t.label and not t.room_id and not _outdoor(t.label)]
    m["rooms"], m["rooms_unlabelled"] = len([r for r in scene.rooms if r.kind != "passage"]), len(unlabelled)
    if unlabelled and not trusted:
        reasons.append(f"{len(unlabelled)} room(s) without a readable label")
    if stray and not trusted:
        reasons.append(f"label outside every room: {', '.join(stray[:4])}")
    if unread and not trusted:
        reasons.append(f"{len(unread)} text item(s) could not be read")

    # ---- plan details vs listing
    spec = scene.spec()
    fully_read = not unlabelled and not unread and not low
    details = []
    bedrooms, toilets = ctx.get("bedrooms"), ctx.get("toilets")
    if bedrooms is not None and spec["bedrooms"] != bedrooms:
        details.append(f"original shows {spec['bedrooms']} bedrooms, listing says {bedrooms}")
    if toilets is not None and spec["toilets"] != toilets:
        details.append(f"original shows {spec['toilets']} toilets, listing says {toilets}")
    from ..qa import _has_extra
    missing_extras = [e for e in ctx.get("extras") or [] if not _has_extra(e, spec["extras"])]
    if details:
        if fully_read or trusted:
            source += details
        else:
            reasons += [d.replace("original shows", "redraw reads") for d in details]
    if missing_extras:
        reasons.append(f"extra room not found on the plan: {', '.join(missing_extras)}")

    # ---- branding
    brand_kw = [_norm(b) for b in (brands or []) if _norm(b)]
    text_all = " ".join(_norm(t.label or "") + " " + _norm(t.dim or "") for t in scene.texts)
    bad = sorted({b for b in brand_kw if b in text_all})
    if bad:
        reasons.append(f"foreign branding text in the redraw: {', '.join(bad)}")

    return {"pass": not reasons and not source, "reasons": reasons, "source_mismatch": source, "metrics": m,
            "bedrooms": spec["bedrooms"], "toilets": spec["toilets"], "extras_found": spec["extras"],
            "spec": spec}


def _outdoor(label: str) -> bool:
    from .rooms import OUTDOOR, SERVICE
    lab = label.upper()
    return any(w in lab for w in OUTDOOR + SERVICE)
