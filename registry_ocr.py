"""
OCR for 99acres registry-transaction tables.

99acres never sends registry rows as JSON: /registry-transactions returns each page
(10 rows) as a server-rendered PNG table. This module turns that PNG into structured rows.

Table layout (fixed by 99acres):
  Registry Date | Agreement Price | Area | Price | Floor No. | Tower / Wing | Purchase Type

Engine: RapidOCR (pip install rapidocr-onnxruntime) - pure pip, bundles its ONNX models,
no system Tesseract needed.

Every row is cross-checked: agreement_price / area ~= price_per_sqft. When OCR misreads the
'₹' glyph as a leading digit, the check fails; we then try dropping that digit and keep the
reading that makes the row consistent. `check` on each row reports the outcome.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Any

COLUMNS = ["registry_date", "agreement_price", "area", "price_per_sqft", "floor", "tower", "purchase_type"]
_HEADER_KEYS = [r"registry|date", r"agreement", r"^area", r"^price", r"floor", r"tower|wing", r"purchase|type"]
# Column left edges as a fraction of image width (measured from 99acres' 1763px render) - used if header OCR fails.
_DEFAULT_LEFTS = [18, 244, 467, 838, 1105, 1328, 1554]
_DEFAULT_WIDTH = 1763

_engine = None


class OCRUnavailable(RuntimeError):
    pass


def _get_engine():
    global _engine
    if _engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as e:
            raise OCRUnavailable("pip install rapidocr-onnxruntime  (needed to read registry tables)") from e
        _engine = RapidOCR()
    return _engine


# ----------------------------------------------------------------------------- value parsers

def _num(s: str | None) -> float | None:
    if not s:
        return None
    m = re.search(r"\d[\d,]*\.?\d*", s)
    return float(m.group(0).replace(",", "")) if m else None


def parse_date(s: str | None) -> str | None:
    if not s:
        return None
    m = re.search(r"(\d{1,2})\s*([A-Za-z]{3})[A-Za-z]*\s*,?\s*(\d{4})", s)
    if not m:
        return None
    try:
        return datetime.strptime(f"{int(m.group(1))} {m.group(2).title()} {m.group(3)}", "%d %b %Y").date().isoformat()
    except ValueError:
        return None


def parse_price(s: str | None) -> float | None:
    """'₹ 3.26 Cr' / '6.55Cr' / '2Cr' / '85 L' -> rupees."""
    if not s:
        return None
    m = re.search(r"(\d[\d,]*\.?\d*)\s*(Cr|Crore|L|Lac|Lakh|K)?", s.replace(" ", " "), re.I)
    if not m:
        return None
    mult = {"cr": 1e7, "crore": 1e7, "l": 1e5, "lac": 1e5, "lakh": 1e5, "k": 1e3}.get((m.group(2) or "").lower(), 1)
    return round(float(m.group(1).replace(",", "")) * mult)


def parse_area(s: str | None) -> tuple[float | None, str | None]:
    """'1756 sqft (Built Up)' -> (1756.0, 'Built Up')"""
    if not s:
        return None, None
    area = _num(s)
    m = re.search(r"\(([^)]+)\)?", s)
    kind = re.sub(r"\s+", " ", m.group(1)).strip(" )") if m else None
    if kind:
        k = kind.lower().replace(" ", "")
        kind = {"builtup": "Built Up", "carpet": "Carpet", "superbuiltup": "Super Built Up", "plot": "Plot"}.get(k, kind)
    return area, kind


def _blank(s: str | None) -> str | None:
    s = (s or "").strip()
    return None if s in ("", "-", "–", "—") else s


# ----------------------------------------------------------------------------- layout

def _column_lefts(boxes: list[dict], width: int) -> tuple[list[float], float]:
    """Header row -> left x of each column, plus the header's bottom y."""
    top = min(b["y0"] for b in boxes)
    header = [b for b in boxes if b["yc"] < top + 45]
    lefts: list[float | None] = []
    for pat in _HEADER_KEYS:
        hit = next((b for b in header if re.search(pat, b["text"].strip(), re.I)), None)
        lefts.append(hit["x0"] if hit else None)
        if hit:
            header.remove(hit)
    scale = width / _DEFAULT_WIDTH
    lefts = [l if l is not None else _DEFAULT_LEFTS[i] * scale for i, l in enumerate(lefts)]
    header_bottom = max((b["y1"] for b in boxes if b["yc"] < top + 45), default=top)
    return lefts, header_bottom


def _rows_by_y(boxes: list[dict], tol: float) -> list[list[dict]]:
    rows: list[list[dict]] = []
    for b in sorted(boxes, key=lambda b: b["yc"]):
        if rows and abs(rows[-1][-1]["yc"] - b["yc"]) <= tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    return rows


# ----------------------------------------------------------------------------- consistency check

def _reconcile(price: float | None, price_label: str | None, area: float | None,
               psf: float | None, psf_label: str | None) -> tuple[float | None, float | None, str]:
    """Validate price/area ~= psf; repair a '₹' read as a leading digit."""
    def ok(p, a, r):
        return p and a and r and abs(p / a - r) / r <= 0.03

    if not (price and area and psf):
        return price, psf, "unverified"
    if ok(price, area, psf):
        return price, psf, "ok"
    # candidates with a spurious leading digit dropped
    def drop_first(label, parser):
        digits = re.search(r"\d[\d,.]*", label or "")
        if not digits or len(digits.group(0).replace(",", "").split(".")[0]) < 2:
            return None
        return parser((label or "")[:digits.start()] + digits.group(0)[1:] + (label or "")[digits.end():])

    price_alt = drop_first(price_label, parse_price)
    psf_alt = drop_first(psf_label, _num)
    for p, r in ((price_alt, psf), (price, psf_alt), (price_alt, psf_alt)):
        if ok(p, area, r):
            return p, r, "repaired"
    return price, psf, "mismatch"


# ----------------------------------------------------------------------------- public API

def parse_registry_image(png: bytes, page: int | None = None) -> list[dict[str, Any]]:
    from PIL import Image

    img = Image.open(io.BytesIO(png)).convert("RGB")
    result, _ = _get_engine()(img)
    if not result:
        return []
    boxes = []
    for quad, text, score in result:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        boxes.append({"x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),
                      "yc": (min(ys) + max(ys)) / 2, "text": str(text), "score": float(score)})

    lefts, header_bottom = _column_lefts(boxes, img.width)
    body = [b for b in boxes if b["yc"] > header_bottom + 5]
    heights = sorted(b["y1"] - b["y0"] for b in body) or [30]
    rows_out = []
    for row in _rows_by_y(body, tol=heights[len(heights) // 2] * 0.8):
        cells: dict[str, list[dict]] = {c: [] for c in COLUMNS}
        for b in row:
            idx = max((i for i, l in enumerate(lefts) if b["x0"] >= l - 20), default=0)
            cells[COLUMNS[idx]].append(b)
        txt = {c: " ".join(x["text"] for x in sorted(v, key=lambda x: x["x0"])).strip() or None for c, v in cells.items()}
        if not txt["registry_date"] and not txt["agreement_price"]:
            continue

        area, area_type = parse_area(txt["area"])
        price, psf, check = _reconcile(parse_price(txt["agreement_price"]), txt["agreement_price"],
                                       area, _num(txt["price_per_sqft"]), txt["price_per_sqft"])
        scores = [b["score"] for b in row]
        rows_out.append({
            "registry_date": parse_date(txt["registry_date"]),
            "registry_date_label": txt["registry_date"],
            "agreement_price_inr": price,
            "agreement_price_label": (txt["agreement_price"] or "").strip() or None,
            "area_sqft": area,
            "area_type": area_type,
            "price_per_sqft": psf,
            "floor": _blank(txt["floor"]),
            "tower": _blank(txt["tower"]),
            "purchase_type": _blank(txt["purchase_type"]),
            "check": check,                       # ok | repaired | mismatch | unverified
            "ocr_confidence": round(min(scores), 3) if scores else None,
            "page": page,
        })
    return rows_out
