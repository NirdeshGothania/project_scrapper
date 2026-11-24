"""
Automated QA for regenerated floor plans (plan §4.4). All three checks must pass.

1. text check     - RapidOCR on original vs redraw: room dimensions + room labels must survive
2. vision check   - Gemini compares both images (with plan_context) and returns structured JSON
3. plan details   - bedrooms / toilets / extras / area text must match plan_context

OCR drops the ' and " marks, so 12'0"X14'0" is read as "120X140". Tokens are normalised to
[A-Z0-9] before comparing, and thresholds (enrich.config.toml [qa]) allow for OCR noise.
"""

from __future__ import annotations

import io
import re
import threading
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from .config import Config

ROOM_KEYWORDS = ["BED", "TOILET", "BATH", "KITCHEN", "LIVING", "DINING", "BAL", "FOYER", "UTILITY", "STUDY",
                 "SERVANT", "MAID", "POOJA", "DRESS", "LOBBY", "PASSAGE", "DECK", "TERRACE", "WASH", "STORE",
                 "FAMILY", "LOUNGE", "ENTRANCE", "SITOUT"]
BRANDING = ["99ACRES", "MAGICBRICKS", "NOBROKER", "WWW", "HTTP"]   # + the builder's name, per project
_DIM = re.compile(r"\d{2,4}X\d{2,4}")
_AREA = re.compile(r"(\d[\d,]{2,6})\s*SQ", re.I)

_ocr_lock = threading.Lock()


def _ocr_texts(image_bytes: bytes) -> list[str]:
    from PIL import Image

    from registry_ocr import _get_engine

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    with _ocr_lock:                                   # one OCR session, used from worker threads
        result, _ = _get_engine()(img)
    return [str(t) for _, t, _ in (result or [])]


def brand_words(builder: str | None) -> list[str]:
    words = [re.sub(r"[^A-Z0-9]", "", w.upper()) for w in (builder or "").split()]
    words = [w for w in words if len(w) >= 4 and w not in ("GROUP", "BUILDERS", "DEVELOPERS", "HOMES", "PROJECTS")]
    return BRANDING + words


def ocr_tokens(image_bytes: bytes, brands: list[str] | None = None, upscale: float = 1.0) -> dict[str, Any]:
    if upscale and upscale > 1:
        from .spec import upscale as _up
        image_bytes = _up(image_bytes, upscale)[0]
    raw = _ocr_texts(image_bytes)
    norm = [re.sub(r"[^A-Z0-9]", "", t.upper().replace("×", "X")) for t in raw]
    dims = Counter(d for t in norm for d in _DIM.findall(t))
    labels = Counter(k for t in norm for k in ROOM_KEYWORDS if k in t)
    areas = [float(m.group(1).replace(",", "")) for t in raw for m in _AREA.finditer(t.upper())]
    branding = sorted({b for t in norm for b in (brands or BRANDING) if b in t})
    return {"raw": raw, "dims": dims, "labels": labels, "areas": areas, "branding": branding}


def _recall(orig: Counter, new: Counter) -> float | None:
    total = sum(orig.values())
    return None if not total else sum((orig & new).values()) / total


def text_check(orig: dict, new: dict, cfg: Config, spec: dict | None = None) -> dict[str, Any]:
    """Compare redraw OCR with the original.

    Reference dimensions = the plan spec (read by the text model from the original) when it has
    enough of them, else OCR of the original. A dimension in the redraw only counts as "new" when it
    is in neither the spec nor the original OCR - OCR of a small blurry original misses text, and
    that used to fail good redraws."""
    from .spec import spec_dims

    q = cfg.qa
    sdims = spec_dims(spec)
    use_spec = sum(sdims.values()) >= q["min_dims_for_text_check"]
    ref_dims = sdims if use_spec else orig["dims"]
    dim_recall = _recall(ref_dims, new["dims"])
    label_recall = _recall(orig["labels"], new["labels"])
    known = orig["dims"] | sdims
    new_dims = sum((new["dims"] - known).values())
    reasons = []
    enough_dims = sum(ref_dims.values()) >= q["min_dims_for_text_check"]
    if enough_dims and dim_recall is not None and dim_recall < q["min_dim_recall"]:
        missing = sorted((ref_dims - new["dims"]).elements())
        reasons.append(f"room dimensions lost: only {dim_recall:.0%} of the original's dimensions found"
                       + (f" (missing {', '.join(missing[:6])})" if missing else ""))
    if enough_dims and new_dims > q["max_new_dims"]:
        extra = sorted((new["dims"] - known).elements())
        reasons.append(f"{new_dims} dimension values appear that are not in the original ({', '.join(extra[:6])})")
    if label_recall is not None and label_recall < q["min_label_recall"]:
        missing = sorted((orig["labels"] - new["labels"]).elements())
        reasons.append(f"room labels missing: {', '.join(missing)}")
    if new["branding"]:
        reasons.append(f"foreign branding text found: {', '.join(new['branding'])}")
    scores = [s for s in (dim_recall, label_recall) if s is not None]
    return {"pass": not reasons, "ocr_match": round(sum(scores) / len(scores), 3) if scores else None,
            "dim_recall": dim_recall, "label_recall": label_recall, "new_dims": new_dims,
            "dims_checked": enough_dims, "dims_reference": "spec" if use_spec else "ocr", "reasons": reasons}


class VisionVerdict(BaseModel):
    same_layout: bool = Field(description="Walls, doors, windows and room positions match the original")
    room_count_original: int
    room_count_new: int
    bedrooms_original: int
    bedrooms_new: int
    toilets_original: int = Field(description="Toilets/bathrooms in the ORIGINAL (0 if none drawn)")
    toilets_new: int
    extras_found: list[str] = Field(description="Extra rooms in the NEW image, e.g. Study, Servant Room, Pooja Room")
    missing_or_changed: list[str] = Field(description="Rooms, labels or dimensions missing or changed in the NEW image")
    has_foreign_branding: bool = Field(description="NEW image shows any logo, watermark, website, phone or builder name")
    has_added_text: bool = Field(description="NEW image adds title, caption, area, price or other text not in the original plan")
    verdict: str = Field(description="'pass' only if the NEW image is a faithful redraw; otherwise 'fail'")


VISION_PROMPT = """You are a strict QA reviewer for redrawn apartment floor plans.
IMAGE 1 is the ORIGINAL floor plan. IMAGE 2 is the NEW redraw.

Unit details supplied with the listing (may themselves be wrong; report what you SEE):
{details}

Compare the two images room by room. Count bedrooms (any room labelled BED / BEDROOM / MASTER BED),
toilets (TOILET / BATH / WC / TOI) and extra rooms in each image.
The NEW image must keep every wall, door, window, room, room label and dimension of the ORIGINAL,
must not invent rooms or dimensions, must not contain any logo/watermark/website/phone/builder name,
and must not add a title, caption, area or price. Titles, captions and area boxes that were in the
ORIGINAL are meant to be removed; do not count their removal as a problem.
The redraw uses a new house style on purpose: differences in colours, fonts, line weights, furniture
icons, image size and margins are NOT problems. Only content counts (walls, doors, windows, rooms,
labels, dimensions). The ORIGINAL is small and may be blurry; read it carefully before reporting a
dimension as changed.
Answer with the JSON schema."""


def vision_check(vertex, orig: tuple[bytes, str], new: tuple[bytes, str], ctx: dict) -> dict[str, Any]:
    details = "\n".join(f"- {k}: {v}" for k, v in {
        "configuration": ctx.get("config"), "bedrooms": ctx.get("bedrooms"),
        "toilets": ctx.get("toilets") if ctx.get("toilets") is not None else "unknown",
        "extra rooms": ", ".join(ctx.get("extras") or []) or "none listed",
        "total area": f"{ctx.get('area_label')} ({ctx.get('area_type')})"}.items())
    res = vertex.generate_json(["IMAGE 1 (ORIGINAL):", orig, "IMAGE 2 (NEW):", new,
                                VISION_PROMPT.format(details=details)], schema=VisionVerdict, temperature=0.0)
    reasons = []
    if str(res.get("verdict", "")).lower() != "pass":
        reasons.append("vision reviewer verdict: fail")
    if not res.get("same_layout"):
        reasons.append("layout differs from the original")
    if res.get("room_count_original") != res.get("room_count_new"):
        reasons.append(f"room count changed {res.get('room_count_original')} -> {res.get('room_count_new')}")
    if res.get("has_foreign_branding"):
        reasons.append("redraw contains foreign branding")
    if res.get("has_added_text"):
        reasons.append("redraw added title/area/price text")
    reasons += [f"changed: {m}" for m in (res.get("missing_or_changed") or [])][:8]
    return {"pass": not reasons, "result": res, "reasons": reasons}


_EXTRA_ALIASES = {"Servant Room": ["servant", "maid", "staff"], "Pooja Room": ["pooja", "puja", "prayer"],
                  "Study": ["study", "office"], "Store Room": ["store"], "Dress Room": ["dress", "wardrobe"]}


def _has_extra(extra: str, found: list[str]) -> bool:
    keys = _EXTRA_ALIASES.get(extra, [extra.split()[0]])
    return any(k.lower() in f.lower() for f in found for k in keys)


def plan_details_check(vision: dict, new_ocr: dict, ctx: dict, cfg: Config) -> dict[str, Any]:
    """Returns pass/reasons and `source_mismatch` when the ORIGINAL itself disagrees with the details."""
    v = vision.get("result") or {}
    reasons, source = [], []
    bedrooms, toilets = ctx.get("bedrooms"), ctx.get("toilets")
    if bedrooms is not None:
        if v.get("bedrooms_original") is not None and v["bedrooms_original"] != bedrooms:
            source.append(f"original shows {v['bedrooms_original']} bedrooms, listing says {bedrooms}")
        if v.get("bedrooms_new") != bedrooms:
            reasons.append(f"redraw shows {v.get('bedrooms_new')} bedrooms, expected {bedrooms}")
    if toilets is not None:
        if v.get("toilets_original") is not None and v["toilets_original"] != toilets:
            source.append(f"original shows {v['toilets_original']} toilets, listing says {toilets}")
        if v.get("toilets_new") != toilets:
            reasons.append(f"redraw shows {v.get('toilets_new')} toilets, expected {toilets}")
    for extra in ctx.get("extras") or []:
        if not _has_extra(extra, v.get("extras_found") or []):
            reasons.append(f"extra room missing in redraw: {extra}")
    area = ctx.get("area_sqft")
    if area:
        tol = cfg.qa["area_tolerance"]
        bad = [a for a in new_ocr.get("areas", []) if abs(a - area) / area > tol]
        if bad:
            reasons.append(f"redraw shows area {bad[0]:.0f} sq.ft, expected {area:.0f}")
    return {"pass": not reasons and not source, "reasons": reasons, "source_mismatch": source,
            "bedrooms": v.get("bedrooms_new"), "toilets": v.get("toilets_new"), "extras_found": v.get("extras_found")}
