"""
Plan details that travel with every floor-plan image (plan §4.1a).

`parse_unit_name()` turns 99acres image names such as
    "3BHK+4T+Study+Servant Room (12), Super Area : 2171 sqft (201.69 sqm), Apartment"
into {bedrooms: 3, toilets: 4, extras: ["Study", "Servant Room"], variant: "12", area_sqft: 2171}.

`build_plan_context()` merges that with the plan entry + project facts. The result drives the
prompt, the QA plan-details check, the info strip, the alt text, the caption and the file name.
Prices and seller names are deliberately NOT part of the context.
"""

from __future__ import annotations

import re
from typing import Any

_EXTRA_CANON = {
    "study": "Study", "servant": "Servant Room", "servantroom": "Servant Room", "servantsroom": "Servant Room",
    "maid": "Servant Room", "maidroom": "Servant Room", "pooja": "Pooja Room", "poojaroom": "Pooja Room",
    "puja": "Pooja Room", "store": "Store Room", "storeroom": "Store Room", "utility": "Utility",
    "family": "Family Lounge", "familylounge": "Family Lounge", "terrace": "Terrace", "lawn": "Lawn",
    "garden": "Garden", "deck": "Deck", "dress": "Dress Room", "dressroom": "Dress Room", "office": "Office Room",
}


def _canon_extra(token: str) -> str:
    key = re.sub(r"[^a-z]", "", token.lower())
    return _EXTRA_CANON.get(key, " ".join(w.capitalize() for w in token.split()))


def parse_unit_name(name: str | None) -> dict[str, Any]:
    """Parse a 99acres floor-plan image name. Unknown parts come back as None / []."""
    out: dict[str, Any] = {"bedrooms": None, "unit_kind": None, "toilets": None, "extras": [],
                           "variant": None, "area_sqft": None}
    if not name:
        return out
    head = name.split(",")[0]                                    # "3BHK+4T+Study+Servant Room (12)"
    m = re.search(r"\(\s*([A-Za-z0-9-]+)\s*\)", head)
    if m:
        out["variant"] = m.group(1)
        head = head[:m.start()] + head[m.end():]
    tokens = [t.strip() for t in head.split("+") if t.strip()]
    for i, tok in enumerate(tokens):
        if i == 0 and (mm := re.match(r"(\d+)\s*(BHK|RK|BR|BED)", tok, re.I)):
            out["bedrooms"], out["unit_kind"] = int(mm.group(1)), mm.group(2).upper()
            continue
        if mm := re.fullmatch(r"(\d+)\s*T(oilets?)?", tok, re.I):
            out["toilets"] = int(mm.group(1))
            continue
        if mm := re.fullmatch(r"(\d+)\s*B(ath(rooms?)?)?", tok, re.I):
            out["toilets"] = int(mm.group(1))
            continue
        out["extras"].append(_canon_extra(tok))
    a = re.search(r"(\d[\d,]*\.?\d*)\s*sq\.?\s*ft", name, re.I)
    if a:
        out["area_sqft"] = float(a.group(1).replace(",", ""))
    return out


def _fmt_area(value: float | None) -> str | None:
    if value is None:
        return None
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def unit_label(bedrooms: int | None, unit_kind: str | None, extras: list[str], toilets: int | None) -> str:
    kind = "RK" if unit_kind == "RK" else "BHK"
    base = f"{bedrooms} {kind}" if bedrooms is not None else "Apartment"
    label = " + ".join([base, *extras])
    if toilets:
        label += f" · {toilets} Toilet{'s' if toilets != 1 else ''}"
    return label


def slugify(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def build_plan_context(plan: dict, image: dict, record: dict, include_status: bool = False) -> dict[str, Any]:
    spec = parse_unit_name(image.get("name"))
    hero = record.get("hero") or {}
    bedrooms = spec["bedrooms"] if spec["bedrooms"] is not None else plan.get("bedrooms")
    area = plan.get("area_sqft") or spec["area_sqft"]
    warnings = []
    if spec["area_sqft"] and plan.get("area_sqft") and abs(spec["area_sqft"] - plan["area_sqft"]) > 1:
        warnings.append(f"area in image name ({spec['area_sqft']}) != plan area_sqft ({plan['area_sqft']})")
    if spec["bedrooms"] is not None and plan.get("bedrooms") is not None and spec["bedrooms"] != plan["bedrooms"]:
        warnings.append(f"bedrooms in image name ({spec['bedrooms']}) != plan bedrooms ({plan['bedrooms']})")

    locality = hero.get("address") or ", ".join(x for x in (hero.get("locality"), hero.get("city")) if x)
    label = unit_label(bedrooms, spec["unit_kind"], spec["extras"], spec["toilets"])
    secondary = (plan.get("area_secondary_label") or "").rstrip(".") or None
    ctx = {
        "plan_id": plan.get("id"),
        "project": hero.get("project_name"),
        "locality": locality,
        "config": plan.get("config"),
        "property_type": plan.get("property_type"),
        "bedrooms": bedrooms,
        "unit_kind": spec["unit_kind"] or "BHK",
        "toilets": spec["toilets"],
        "extras": spec["extras"],
        "variant": spec["variant"],
        "area_sqft": area,
        "area_label": plan.get("area_label"),
        "area_secondary_label": secondary,
        "area_type": plan.get("area_type"),
        "construction_status": plan.get("construction_status") if include_status else None,
        "label": label,
        "warnings": warnings,
    }
    return ctx


def unit_spec(ctx: dict) -> dict:
    """The compact spec stored on the plan entry in project.homish.json."""
    return {k: ctx[k] for k in ("bedrooms", "toilets", "extras", "variant", "label")}


def strip_lines(ctx: dict, show_variant: bool = False) -> list[str]:
    # The "(12)" in 99acres names is 99acres' own index, not the builder's unit type ("Type D1"),
    # so it is not printed by default; it is still used in the file name to keep names unique.
    line1 = ctx["label"] + (f" · Type {ctx['variant']}" if show_variant and ctx.get("variant") else "")
    area = _fmt_area(ctx.get("area_sqft"))
    line2_parts = []
    if area:
        line2_parts.append(f"{area} sq.ft" + (f" ({ctx['area_secondary_label']})" if ctx.get("area_secondary_label") else ""))
    if ctx.get("area_type"):
        line2_parts.append(ctx["area_type"])
    if ctx.get("construction_status"):
        line2_parts.append(ctx["construction_status"])
    line3 = ", ".join(x for x in (ctx.get("project"), ctx.get("locality")) if x)
    return [line for line in (line1, " · ".join(line2_parts), line3) if line]


def alt_text(ctx: dict) -> str:
    base = " + ".join([f"{ctx['bedrooms']} {ctx['unit_kind']}" if ctx.get("bedrooms") is not None else "Apartment",
                       *ctx.get("extras", [])])
    parts = [f"{base} floor plan"]
    if ctx.get("toilets"):
        parts.append(f"{ctx['toilets']} toilets")
    area = _fmt_area(ctx.get("area_sqft"))
    if area:
        kind = (ctx.get("area_type") or "").replace(" Area", "").lower()
        parts.append(f"{area} sq.ft" + (f" {kind}" if kind else ""))
    if ctx.get("project"):
        parts.append(", ".join(x for x in (ctx["project"], (ctx.get("locality") or "").split(",")[0]) if x))
    return ", ".join(parts)


def caption(ctx: dict) -> str:
    area = _fmt_area(ctx.get("area_sqft"))
    return ctx["label"] + (f" · {area} sq.ft" if area else "")


def file_slug(ctx: dict) -> str:
    parts = [f"{ctx['bedrooms']}{ctx['unit_kind'].lower()}" if ctx.get("bedrooms") is not None else "unit"]
    if ctx.get("toilets"):
        parts.append(f"{ctx['toilets']}t")
    parts += [slugify(e) for e in ctx.get("extras", [])]
    if ctx.get("area_sqft"):
        parts.append(f"{int(round(ctx['area_sqft']))}sqft")
    if ctx.get("variant"):
        parts.append(f"type{slugify(str(ctx['variant']))}")
    return slugify("-".join(parts))[:90]
