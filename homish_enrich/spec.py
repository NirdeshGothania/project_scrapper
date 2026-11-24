"""
Plan spec: the text model reads the ORIGINAL plan once, before any image is generated, and lists
every room with its label and dimension exactly as written.

Used three ways:
  1. checklist in the image prompt   - the image model is told exactly which text must appear
  2. reference for the OCR check     - the 99acres originals are small and blurry, so OCR alone
                                       misses dimensions and made good redraws look like they
                                       "invented" dimensions
  3. pre-check                       - if the drawing itself disagrees with the listing (bedrooms /
                                       toilets), the plan goes to review before any image is paid for

Cached in the manifest per source image, so retries and reruns don't call the model again.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

SPEC_VERSION = "spec-v1"


class Room(BaseModel):
    label: str = Field(description='Room label exactly as written on the plan, e.g. "MASTER BED RM.", "TOI.", "5\'6\\" WD BAL"')
    dimension: str = Field(description='Dimension exactly as written, e.g. 12\'0"X14\'0" or 3\'7" WIDE; "" if the room has none')


class PlanSpec(BaseModel):
    rooms: list[Room] = Field(description="Every labelled space inside the plan, in reading order (top-left to bottom-right)")
    bedrooms: int = Field(description="Rooms labelled BED / BEDROOM / BED RM / MASTER BED")
    toilets: int = Field(description="Rooms labelled TOILET / TOI / BATH / WC / POWDER")
    extras: list[str] = Field(description="Other named rooms such as Study, Servant Room, Pooja Room, Store")
    has_entrance_marker: bool = Field(description="An entrance arrow/triangle is drawn")
    has_north_arrow: bool
    text_to_remove: list[str] = Field(description="Titles, unit-type captions, area boxes, logos, watermarks, website names")
    readable: bool = Field(description="false if most room text cannot be read")


SPEC_PROMPT = """Read this apartment floor plan carefully. List EVERY labelled room or space inside the plan
(bedrooms, toilets, kitchen, living, dining, foyer, balconies, utility, passages, shafts if labelled...).
Copy each label and dimension EXACTLY as written - same abbreviations, punctuation, feet/inch marks and
capital letters (e.g. "TOI." not "TOILET", 12'0"X14'0" not 12 x 14). Zoom in on small rooms; tiny text
matters. If a dimension is unreadable, use "". Do not guess.

Text outside the plan (titles like "2 BED ROOM", captions like "Level 2 Type C1", "SALEABLE AREA ...",
logos, watermarks, website names) is NOT a room: list it under text_to_remove.
Answer with the JSON schema."""

_DIM_NORM = re.compile(r"[^A-Z0-9]")
DIM_PATTERN = re.compile(r"\d{2,4}X\d{2,4}")


def norm_dim(text: str) -> str:
    """12'0"X14'0" / 12'0" x 14'0" / 12'0''×14'0'' -> 120X140 (same normalisation the OCR check uses)."""
    return _DIM_NORM.sub("", (text or "").upper().replace("×", "X"))


def spec_dims(spec: dict | None) -> Counter:
    out: Counter = Counter()
    for r in (spec or {}).get("rooms") or []:
        out.update(DIM_PATTERN.findall(norm_dim(r.get("dimension", ""))))
    return out


def upscale(image_bytes: bytes, factor: float) -> tuple[bytes, str]:
    """Upscale small originals (LANCZOS) so tiny dimension text is easier to read. Returns PNG."""
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if factor and factor > 1 and max(img.size) * factor <= 4096:
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue(), "image/png"


def extract_spec(vertex, image_bytes: bytes, factor: float = 2.0) -> dict[str, Any]:
    data, mime = upscale(image_bytes, factor)
    return vertex.generate_json([(data, mime), SPEC_PROMPT], schema=PlanSpec, temperature=0.0)


def checklist(spec: dict | None, limit: int = 40) -> str:
    rooms = [r for r in (spec or {}).get("rooms") or [] if r.get("label")]
    if not rooms:
        return ""
    lines = [f'  - {r["label"]}' + (f'  —  {r["dimension"]}' if r.get("dimension") else "") for r in rooms[:limit]]
    return ("ROOM CHECKLIST (read from the plan to redraw; each must appear once, with exactly this text):\n"
            + "\n".join(lines))


def precheck(spec: dict | None, ctx: dict) -> list[str]:
    """Disagreements between the drawing and the listing details (the plan needs a person)."""
    if not spec or not spec.get("readable", True):
        return []
    out = []
    if ctx.get("bedrooms") is not None and spec.get("bedrooms") is not None and spec["bedrooms"] != ctx["bedrooms"]:
        out.append(f"original shows {spec['bedrooms']} bedrooms, listing says {ctx['bedrooms']}")
    if ctx.get("toilets") is not None and spec.get("toilets") is not None and spec["toilets"] != ctx["toilets"]:
        out.append(f"original shows {spec['toilets']} toilets, listing says {ctx['toilets']}")
    return out
