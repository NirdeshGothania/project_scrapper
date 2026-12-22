"""
99acres project-page scraper (Selenium) -> Homish project schema (§4.1 - §4.11).

How it works
------------
1. Selenium opens the project page in Chrome (headless by default). This gives a real
   browser session (cookies, origin, headers) that 99acres accepts.
2. `window.__initialData__` (the server-rendered Redux state) is read from the page.
   It holds hero, overview, amenities, specifications, locality, reviews, developer,
   FAQs, brochure, banks, and a preview of resale/rental listings.
3. Inside that same browser session, the scraper calls the same-origin JSON endpoints
   the page itself uses for lazy sections:
     - /api-aggregator/discovery/v2/project-details  (stage=SCROLL_CLICK)
           -> every floor plan of every BHK config + quarterly price-trend series
     - /registry-transactions  (rt_page=N)           -> registry summary + rows; rows come as a
                                                        PNG table per page and are OCR'd (registry_ocr.py)
     - /api-aggregator/discovery/srp/search          -> ALL resale / rent / PG listings
   Headless Chrome is served a non-hydrating page, so the scraper uses these
   endpoints rather than clicking through the rendered widgets.
4. Fallback: if the API call fails, it scrolls and clicks the rendered floor-plan tabs
   and reads the price-trend table from the DOM. That only works with --show-browser,
   because the page does not hydrate under headless Chrome.

Usage (scrape -> floor-plan redraw -> description -> upload bundle, see pipeline.py)
-----
  python scraper_99acres.py "https://www.99acres.com/prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172"
  python scraper_99acres.py URL1 URL2 URL3 --workers 3          # three projects at once
  python scraper_99acres.py --csv project_links/batches/bengaluru_tosif.csv   # a CSV with a Links column
  python scraper_99acres.py --urls-file links.txt               # or a text file, one link per line
  python scraper_99acres.py URL --no-description                # no Google Cloud call at all
  python scraper_99acres.py URL --reuse-scrape                  # rebuild the bundle from the last scrape
  python scraper_99acres.py URL --scrape-only                   # raw record only (work/project.scraped.json)
  python scraper_99acres.py URL --show-browser                  # visible Chrome
  python scraper_99acres.py URL --chrome-profile "C:/chrome-99acres"  # reuse a logged-in profile
  python scraper_99acres.py --html web_struct.txt               # offline parse of a saved page
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup

log = logging.getLogger("scraper_99acres")

# ======================================================================================
# Generic helpers
# ======================================================================================


def dig(obj: Any, *path, default=None):
    """Safe nested get: dig(d, 'a', 'b', 0, 'c')."""
    cur = obj
    for key in path:
        try:
            cur = cur[key]
        except (KeyError, IndexError, TypeError):
            return default
    return default if cur is None else cur


def clean(text: Any) -> str | None:
    if text is None:
        return None
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text or None


def to_number(text: Any) -> float | None:
    """'₹19,750/ sqft' -> 19750.0 ; '11.3%' -> 11.3"""
    if text is None or text == "":
        return None
    if isinstance(text, (int, float)):
        return float(text)
    m = re.search(r"-?\d[\d,]*\.?\d*", str(text))
    return float(m.group(0).replace(",", "")) if m else None


def parse_inr_label(label: str | None) -> float | None:
    """'₹ 2.55 Cr' -> 25500000 ; '85 L' -> 8500000 (single values only)."""
    if not label:
        return None
    m = re.search(r"([\d.,]+)\s*(Cr|Crore|L|Lac|Lakh|K)?", label, re.I)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    mult = {"cr": 1e7, "crore": 1e7, "l": 1e5, "lac": 1e5, "lakh": 1e5, "k": 1e3}.get((m.group(2) or "").lower(), 1)
    return round(val * mult)


def epoch_to_iso(value: Any) -> str | None:
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).date().isoformat()
    except (TypeError, ValueError, OSError):
        return None


def best_image(variants: dict | None) -> str | None:
    if not variants:
        return None
    for k in ("ORIGINAL", "LARGE", "OPTIMISED", "MEDIUM", "MOBILE", "SMALL"):
        if variants.get(k):
            return variants[k]
    return next((v for v in variants.values() if v), None)


def abs_url(url: str | None) -> str | None:
    if not url:
        return None
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        return "https://www.99acres.com" + url
    return url


def distance_km(label: str | None) -> float | None:
    if not label:
        return None
    m = re.search(r"([\d.]+)\s*(km|kms|m|mtrs|meters|metres)\b", label, re.I)
    if not m:
        return None
    val = float(m.group(1))
    return round(val if m.group(2).lower().startswith("k") else val / 1000, 3)


def extract_initial_data(html: str) -> dict:
    """Pull the window.__initialData__ JSON object out of raw page HTML."""
    m = re.search(r"window\.__initialData__\s*=\s*", html)
    if not m:
        raise ValueError("window.__initialData__ not found in HTML")
    obj, _ = json.JSONDecoder().raw_decode(html, m.end())
    return obj


def extract_ld_json(html: str) -> list[dict]:
    out = []
    for m in re.finditer(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        try:
            out.append(json.loads(m.group(1)))
        except json.JSONDecodeError:
            continue
    return out


# ======================================================================================
# DOM parsers (fallback path + offline mode)
# ======================================================================================


def _cls(part: str):
    """Match CSS-module class names (e.g. 'FloorPlanCardV2__xidFpCard')."""
    return lambda c: bool(c) and part in c


def parse_floor_plan_cards(fragment: str, config_label: str | None) -> list[dict]:
    soup = BeautifulSoup(fragment, "html.parser")
    plans = []
    for card in soup.find_all(class_=_cls("FloorPlanCardV2__xidFpCard")):
        area_box = card.find(class_=_cls("FloorPlanCardV2__areaDisplay"))
        area_primary = area_secondary = None
        if area_box:
            first = area_box.find("span")
            area_primary = clean(first.get_text()) if first else None
            sub = area_box.find(class_=_cls("FloorPlanCardV2__areaSubheading"))
            if sub:
                area_secondary = (clean(sub.get_text()) or "").strip("()") or None
        type_el = card.find(class_=_cls("FloorPlanCardV2__areaType"))
        parts = [p.strip() for p in (clean(type_el.get_text()) or "").split("|")] if type_el else []
        price_el = card.find(class_=_cls("FloorPlanCardV2__priceDisplay"))
        price_label = clean(price_el.get_text()) if price_el else None
        img = card.find("img")
        img_src = (img.get("src") or img.get("data-src")) if img else None
        status = []
        for pc in card.find_all(class_=_cls("priceCards__singleCard")):
            status += [t for t in (clean(p.get_text()) for p in pc.find_all("p")) if t]
        plans.append({
            "config_id": None,
            "config": config_label,
            "bhk": parts[1] if len(parts) > 1 else None,
            "area_type": parts[0] if parts else None,
            "area_sqft": to_number(area_primary),
            "area_label": area_primary,
            "area_secondary_label": area_secondary,
            "price_inr": parse_inr_label(price_label),
            "price_label": price_label,
            "construction_status": " | ".join(status) or None,
            "images_2d": [],
            "images_3d": [img_src] if img_src and "3D" in img_src.upper() else [],
            "image": img_src,
            "source": "dom",
        })
    return plans


def parse_price_trends_dom(fragment: str) -> dict:
    soup = BeautifulSoup(fragment, "html.parser")
    out: dict[str, Any] = {"insights": [], "rate_on_99acres": None, "comparison_table": []}
    out["insights"] = [t for t in (clean(li.get_text(" ")) for li in soup.find_all(class_=_cls("pic__insightTuple"))) if t]
    text = soup.get_text(" | ", strip=True)
    m = re.search(r"RATE ON 99ACRES\s*\(([^)]+)\)\s*\|\s*₹?\s*\|?\s*([\d,]+)", text)
    if m:
        out["rate_area_basis"], out["rate_on_99acres"] = m.group(1), to_number(m.group(2))
    table = soup.find("table", class_=_cls("compareTableDesk__priceTable"))
    if table:
        for tr in table.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < 6:
                continue
            a = tds[1].find("a")

            def pct(td):
                v = to_number(td.get_text())
                tri = " ".join((td.find(class_=_cls("compareTableDesk__tri")) or {}).get("class", []) or [])
                return -abs(v) if v is not None and "red" in tri.lower() else v

            out["comparison_table"].append({
                "name": clean(tds[1].get_text()),
                "type": "PROJECT" if "compareTableDesk__active" in " ".join(tr.get("class") or []) else "LOCALITY",
                "url": abs_url(a.get("href")) if a and a.get("href") else None,
                "current_price_per_sqft": to_number(tds[2].get_text()),
                "change_pct_1y": pct(tds[3]), "change_pct_3y": pct(tds[4]), "change_pct_5y": pct(tds[5]),
            })
    return out


def parse_specifications(raw: str | None) -> list[dict]:
    """'STRUCTURE\\r\\nRCC framed…\\r\\n\\r\\nLIFTS\\r\\n…' -> [{'heading','items'}]"""
    if not raw:
        return []
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    sections = []
    for block in re.split(r"\n\s*\n", raw):
        lines = [ln.strip(" •-\t") for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1:
            sections.append({"heading": None, "items": lines})
        else:
            sections.append({"heading": lines[0].title() if lines[0].isupper() else lines[0], "items": lines[1:]})
    return sections


# ======================================================================================
# Normalisers for API payloads
# ======================================================================================


def normalise_floor_plans_api(fp_component: dict) -> list[dict]:
    plans = []
    for cfg in dig(fp_component, "configurations", "tuples", default=[]):
        for grp in cfg.get("groups", []):
            for t in grp.get("tuples", []):
                area = t.get("area") or {}
                imgs = t.get("images") or {}
                plans.append({
                    "id": t.get("id"),
                    "config_id": cfg.get("id"),
                    "config": cfg.get("label"),
                    "bhk": cfg.get("configLabel"),
                    "bedrooms": cfg.get("bedroom"),
                    "property_type": cfg.get("propertyTypeLabel"),
                    "group": grp.get("id"),
                    "area_type": dig(area, "type", "label"),
                    "area_sqft": area.get("min"),
                    "area_sqft_max": area.get("max") if area.get("max") != area.get("min") else None,
                    "area_label": area.get("display"),
                    "area_secondary_label": area.get("secondaryDisplay"),
                    "price_inr": dig(t, "price", "min"),
                    "price_inr_max": dig(t, "price", "max") if dig(t, "price", "max") != dig(t, "price", "min") else None,
                    "price_label": dig(t, "price", "label"),
                    "price_note": dig(t, "price", "secondaryLabel"),
                    "price_per_sqft": round(dig(t, "price", "min") / area["min"]) if dig(t, "price", "min") and area.get("min") else None,
                    "construction_status": dig(t, "constructionStatusCard", "label") or dig(t, "topPointers", "constructionStatus", "label"),
                    "images_2d": [{"name": i.get("name"), "alt": i.get("altTag"), "url": best_image(i.get("variants"))}
                                  for i in imgs.get("2D", [])],
                    "images_3d": [{"image": dig(i, "variants", "SMALL"), "viewer_url": dig(i, "variants", "LARGE")}
                                  for i in imgs.get("3D", [])],
                    "sellers": [{"name": s.get("companyName") or s.get("name"), "type": s.get("label")}
                                for s in dig(t, "sellers", "tuples", default=[])],
                    "source": "api",
                })
    return plans


def _trend_series(t: dict) -> dict:
    pts = t.get("dataPoints") or []
    priced = [p for p in pts if p.get("yVal") is not None]   # the running quarter has no value yet
    return {
        "id": t.get("id"),
        "type": t.get("label"),             # PROJECT / LOCALITY / SOCIETY
        "name": t.get("name"),
        "change_pct_1y": t.get("last1year"),
        "change_pct_3y": t.get("last3year"),
        "change_pct_5y": t.get("last5year"),
        "current_price_per_sqft": priced[-1]["yVal"] if priced else None,
        "current_quarter": priced[-1].get("quarterLabel") if priced else None,
        "unit": priced[-1].get("yValLocalizedUnit") if priced else None,
        "quarterly": [{"quarter": p.get("quarterLabel"), "date": p.get("xVal"), "price_per_sqft": p.get("yVal")} for p in pts],
    }


def normalise_price_trends_api(pt_component: dict) -> dict:
    resp = pt_component.get("priceTrendsResponse") or {}
    project = [_trend_series(t) for t in resp.get("societyTrends", [])]
    locality = [_trend_series(t) for t in resp.get("localityTrends", [])]
    return {
        "basis": resp.get("overviewContent"),
        "segment": resp.get("id"),                       # RESALE
        "property_type": resp.get("currentPropType"),
        "insights": [c.get("label") + (f" {c['subLabel']}" if c.get("subLabel") else "")
                     for c in dig(pt_component, "priceTrendCards", "priceTrendCardsList", default=[])],
        "project_trend": project,
        "locality_trend": locality,
        "comparison_table": [{k: s[k] for k in ("name", "type", "current_price_per_sqft", "change_pct_1y", "change_pct_3y", "change_pct_5y")}
                             for s in project + locality],
        "source": "api",
    }


def normalise_listing(p: dict) -> dict:
    fmt = p.get("FORMATTED") or {}
    return {
        "id": p.get("PROP_ID") or p.get("SPID"),
        "preference": {"S": "buy", "R": "rent", "P": "pg"}.get(p.get("PREFERENCE"), p.get("PREFERENCE")),
        "heading": p.get("PROP_HEADING"),
        "property_type": p.get("PROPERTY_TYPE"),
        "bedrooms": to_number(p.get("BEDROOM_NUM")),
        "bathrooms": to_number(p.get("BATHROOM_NUM")),
        "balconies": to_number(p.get("BALCONY_NUM")),
        "price_inr": to_number(p.get("MIN_PRICE") or p.get("PRICE")),
        "price_label": fmt.get("PRICE_IN_WORDS") or p.get("PRICE"),
        "deposit": p.get("DEPOSIT"),
        "price_per_sqft": to_number(p.get("PRICE_SQFT") or p.get("PRICE_PER_UNIT_AREA")),
        "area_sqft": to_number(p.get("SUPERBUILTUP_SQFT") or p.get("SUPERBUILTUP_AREA") or p.get("AREA")),
        "area_type": p.get("AREA_TYPE") or ("Super Built-up Area" if p.get("SUPERBUILTUP_AREA") else None),
        "floor": p.get("FLOOR_NUM"),
        "total_floors": p.get("TOTAL_FLOOR"),
        "furnishing": fmt.get("FURNISH_LABEL"),
        "availability": p.get("AVAILABILITY"),
        "age": p.get("AGE"),
        "usps": p.get("TOP_USPS"),
        "description": clean(p.get("DESCRIPTION")),
        "photo": p.get("PHOTO_URL"),
        "posted_on": epoch_to_iso(int(p["POSTING_DATE"]) // 1000) if str(p.get("POSTING_DATE", "")).isdigit() else None,
        "verified": p.get("VERIFIED") == "Y",
        "posted_by": p.get("CLASS_LABEL") or p.get("CLASS"),
        "dealer": p.get("CONTACT_COMPANY_NAME") or p.get("CONTACT_NAME"),
        "rera_registration_id": p.get("RERA_REGISTRATION_ID") or None,
        "url": abs_url(p.get("PD_URL") or p.get("PROP_DETAILS_URL")),
        "lat": to_number(dig(p, "MAP_DETAILS", "LATITUDE")),
        "lng": to_number(dig(p, "MAP_DETAILS", "LONGITUDE")),
    }


def _facet(facets: dict, key: str) -> list[dict]:
    return [{"id": f.get("id"), "label": f.get("label"), "count": f.get("count")}
            for f in (facets or {}).get(key, []) if f.get("count")]


def homes_block(search: dict | None, listings: list[dict] | None, fallback: dict | None = None) -> dict:
    """search: first SRP page (count/facets/meta); fallback: the embedded preview (has CONFIGURATION facet)."""
    search = search or fallback or {}
    facets = {**((fallback or {}).get("facets") or {}), **(search.get("facets") or {})}
    for key in ("CONFIGURATION", "PROPERTY_TYPE"):
        if not _facet(search.get("facets") or {}, key) and fallback:
            facets[key] = (fallback.get("facets") or {}).get(key, [])
    meta = search.get("metaTagInfo") or {}
    raw = listings if listings is not None else (search.get("properties") or [])
    return {
        "count": search.get("count", 0),
        "scraped": len(raw),
        "listing_page_url": meta.get("CANONICAL_URL") or meta.get("SEO_URL"),
        "by_configuration": _facet(facets, "CONFIGURATION"),
        "by_property_type": _facet(facets, "PROPERTY_TYPE"),
        "by_furnishing": _facet(facets, "FURNISH"),
        "by_sharing": _facet(facets, "SHARING_COUNT"),
        "listings": [normalise_listing(p) for p in raw],
    }


def find_rera(*blobs: Any) -> list[str]:
    """Collect RERA registration numbers from project-level JSON (not listings/recos)."""
    skip = {"collaborativeProjectRecommendations", "similarProjectRecommendations", "newLaunchProjectRecommendation",
            "builderProjects", "resaleProperties", "rentalProperties", "sellerComponent", "properties", "recommendations"}
    found: set[str] = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in skip:
                    continue
                if isinstance(v, str) and "rera" in k.lower() and re.search(r"(number|no|id)$", k.lower()) and v.strip():
                    found.add(v.strip())
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)
        elif isinstance(o, str):
            found.update(re.findall(r"PRM/[A-Z]{2}/RERA/[\w/]+", o))

    for b in blobs:
        walk(b)
    return sorted(found)


# ======================================================================================
# Record builder: all sources -> Homish schema
# ======================================================================================


AMENITY_GROUPS = {"SPORTS": "Sports & Fitness", "ENTMT": "Leisure & Entertainment", "CONV": "Convenience",
                  "SERV": "Services & Safety", "ECO": "Eco-friendly", "OTHER": "Other"}


def build_record(initial: dict, url: str, extra: dict, ld_json: list[dict]) -> dict:
    pd = dig(initial, "projectDetailState", "pageData", default={})
    comps = pd.get("components") or {}
    basic = pd.get("basicDetails") or {}
    common = pd.get("commonElements") or {}
    s = comps.get("summaryLayer") or {}
    more = comps.get("moreAboutProject") or {}
    layer = more.get("layerContent") or {}
    builder = comps.get("builder") or {}
    reviews = comps.get("societyReviewDetails") or {}
    rei = comps.get("reiOverview") or {}
    loc = basic.get("location") or {}
    rec_params = dig(comps, "similarProjectRecommendations", "params") or dig(comps, "collaborativeProjectRecommendations", "params") or {}

    details = extra.get("project_details") or {}           # stage=SCROLL_CLICK payload (projects[0])
    d_comps = details.get("components") or {}
    registry_api = extra.get("registry") or {}
    reg = registry_api.get("registryTransaction") or comps.get("registryTransactions") or {}

    config_cards = [{
        "id": dig(c, "configInfo", "id"),
        "label": dig(c, "configInfo", "label"),
        "property_type": dig(c, "configInfo", "subLabel"),
        "area_type": dig(c, "area", "type", "label"),
        "area_min_sqft": dig(c, "area", "min"),
        "area_max_sqft": dig(c, "area", "max"),
        "area_label": dig(c, "area", "display"),
        "area_secondary_label": dig(c, "area", "secondaryDisplay"),
        "price_min_inr": dig(c, "price", "min"),
        "price_max_inr": dig(c, "price", "max"),
        "price_label": dig(c, "price", "label"),
        "price_note": dig(c, "price", "secondaryLabel"),
    } for c in dig(s, "configCards", "cards", default=[])]

    rera_ids = find_rera(comps.get("summaryLayer"), basic, details.get("basicDetails"), details.get("commonElements"))

    # ---------------------------------------------------------------- §4.1 Hero + Snapshot
    hero = {
        "project_name": basic.get("name") or s.get("name"),
        "builder": builder.get("name") or dig(pd, "marketing", "builderName"),
        "address": s.get("address"),
        "street_address": basic.get("streetAddress"),
        "postal_code": basic.get("postalCode"),
        "locality": loc.get("localityName"),
        "city": loc.get("cityName"),
        "state": loc.get("stateName"),
        "price_range": {
            "min_inr": dig(basic, "price", "min"),
            "max_inr": dig(basic, "price", "max"),
            "label": dig(s, "price", "label") or dig(basic, "price", "label"),
            "note": dig(s, "price", "footerText"),
            "basis": dig(basic, "price", "heading"),
        },
        "bhk_range": dig(s, "configCards", "configLabel"),
        "configurations": [c["label"] for c in config_cards],
        "construction_status": dig(s, "constructionStatus", "label"),
        "construction_status_code": dig(s, "constructionStatus", "value"),
        "possession": dig(s, "constructionStageInfo", "possessionLabel"),
        "phases": [clean(f"{t.get('label')} {t.get('subLabel') or ''}") for t in dig(s, "constructionStageInfo", "data", "tuples", default=[])],
        "rera": {"registered": bool(rera_ids), "registration_numbers": rera_ids,
                 "note": None if rera_ids else "No RERA number published on 99acres for this project (common for projects completed before RERA, 2017)."},
        "tags": [t.get("label") for t in s.get("tags", [])],
        "key_highlights": [k.get("text") for k in basic.get("keyHighlights") or common.get("keyHighlights") or []],
        "why_consider": dig(comps, "usp", "tuples", default=[]),
        "rating": {"overall": dig(s, "ratings", "ratingTab", "overall"), "total_reviews": dig(s, "ratings", "ratingTab", "totalCount")},
        "logo": best_image(dig(s, "logo", "variants")),
        "hero_gallery": [{"alt": p.get("altTag"), "url": best_image(p.get("variants"))} for p in dig(s, "coverImage", "photoGrids", default=[])],
        "media_count": s.get("mediaCount"),
    }

    # ---------------------------------------------------------------- §4.2 Overview facts
    total_area = layer.get("totalArea") or {}
    govt = d_comps.get("govtCharges") or details.get("govtCharges") or pd.get("govtCharges") or {}
    overview = {
        "total_units": layer.get("unitCount"),
        "towers": layer.get("towerCount"),
        "floors": layer.get("floorCount"),
        "project_area": total_area.get("display"),
        "project_area_secondary": total_area.get("secondaryDisplay"),
        "open_area_pct": layer.get("openAreaPercentage"),
        "status": dig(s, "constructionStatus", "label"),
        "launch_date": None,   # not published by 99acres for this page type
        "possession": dig(s, "constructionStageInfo", "possessionLabel"),
        "completion_date": epoch_to_iso(dig(s, "completionDate", "value")),
        "rera_ids": rera_ids,
        "avg_price_per_sqft": {
            "new_booking": to_number(rec_params.get("newBookingPriceSqft")),
            "resale": to_number(rec_params.get("resalePriceSqft")),
            "price_trend_current": dig(extra, "price_trends", "project_trend", 0, "current_price_per_sqft")
                                   or dig(extra, "price_trends", "rate_on_99acres"),
        },
        "property_types": sorted({c["property_type"] for c in config_cards if c.get("property_type")}),
        "configurations": config_cards,
        "description": more.get("description"),
        "documents": {
            "brochure_pdf": dig(comps, "documents", "brochureDocument", "variants", "ORIGINAL") or dig(comps, "documents", "primaryDownloadUrl"),
            "payment_plan_pdf": dig(comps, "documents", "priceListDocument", "variants", "ORIGINAL"),
            "brochure_pages": to_number(dig(comps, "documents", "metaData", "pageCount")),
        },
        "govt_charges": {
            "scope": clean(govt.get("subHeading")),
            "charges": [{"name": t.get("title"), "rules": t.get("points")} for t in govt.get("tuples", [])],
            "statutory": [{"type": t.get("type"), "name": t.get("title"),
                           "table": t.get("gridData"), "text": t.get("singleLineText"), "notes": t.get("comments")}
                          for t in govt.get("statutoryCharges", [])],
        } if govt else None,
    }

    # ---------------------------------------------------------------- §4.3 Location & Neighbourhood
    location = {
        "latitude": loc.get("latitude"),
        "longitude": loc.get("longitude"),
        "map_url": f"https://www.google.com/maps?q={loc['latitude']},{loc['longitude']}" if loc.get("latitude") else None,
        "nearby": [{"category": t.get("category"), "name": t.get("heading"), "distance": t.get("subHeading"),
                    "distance_km": distance_km(t.get("subHeading"))}
                   for t in dig(comps, "locationHighlights", "tuples", default=[])],
        "neighbourhood_summary": dig(comps, "locationHighlights", "locationHighlightsDescription", "description"),
        "locality": {
            "name": loc.get("localityName"),
            "title": rei.get("title"),
            "subtitle": rei.get("subTitle"),
            "rating": dig(rei, "ratings", "ratings"),
            "rating_basis": dig(rei, "ratings", "subTitle"),
            "rankings": [{"segment": li.get("id"), "points": [p.get("title") for p in li.get("pointers", [])]} for li in rei.get("localityInsights", [])],
            "points_to_consider": [{"title": t.get("title"), "points": [p.get("title") for p in t.get("pointers", [])]}
                                   for t in dig(rei, "pointsToConsider", "tuples", default=[])],
            "overview_url": abs_url(rei.get("canonicalURL")),
        },
    }

    # ---------------------------------------------------------------- §4.4 Homes in this project
    searches = extra.get("searches") or {}
    homes = {
        "buy": homes_block(dig(searches, "S", "first"), dig(searches, "S", "listings"), dig(comps, "resaleProperties", "data")),
        "rent": homes_block(dig(searches, "R", "first"), dig(searches, "R", "listings"), dig(comps, "rentalProperties", "data")),
        "shared_living": homes_block(dig(searches, "P", "first"), dig(searches, "P", "listings")),
    }

    # ---------------------------------------------------------------- §4.5 Floor plans & pricing
    plans = extra.get("floor_plans") or []
    floor_plans = {
        "configs": [{**c, "plan_count": sum(1 for p in plans if p.get("config_id") == c["id"] or p.get("config") == f"{c['label']} {c['property_type']}")}
                    for c in config_cards],
        "plans": plans,
        "source": plans[0]["source"] if plans else None,
    }

    # ---------------------------------------------------------------- §4.6 Price insights
    price_insights = {
        **(extra.get("price_trends") or {}),
        "registry_avg": [clean(f"{t.get('label')} {t.get('subLabel') or ''}") for t in dig(reg, "summaryTiles", "tuples", default=[])],
    }

    # ---------------------------------------------------------------- §4.7 Amenities & Specifications
    groups: dict[str, list] = {}
    for f in dig(comps, "facilities", "tuples", default=[]):
        groups.setdefault(f.get("category") or "OTHER", []).append(
            {"name": f.get("label"), "premium": f.get("tag") == "PREMIUM", "key": f.get("discriminator"), "icon": f.get("iconUrl")})
    amenities = {
        "count": sum(len(v) for v in groups.values()),
        "groups": [{"category": AMENITY_GROUPS.get(k, k.replace("_", " ").title()), "code": k, "items": v} for k, v in groups.items()],
        "summary": dig(comps, "facilities", "facilitiesDescription", "description"),
    }
    spec_raw = layer.get("specifications") or more.get("specificationSubHeading")
    specifications = {"sections": parse_specifications(spec_raw)}

    # ---------------------------------------------------------------- §4.8 Recent transactions
    reg_rows = extra.get("registry_rows") or []
    psfs = sorted(r["price_per_sqft"] for r in reg_rows if r.get("price_per_sqft"))
    dates = sorted(r["registry_date"] for r in reg_rows if r.get("registry_date"))
    checks: dict[str, int] = {}
    for r in reg_rows:
        checks[r.get("check", "n/a")] = checks.get(r.get("check", "n/a"), 0) + 1
    transactions = {
        "summary": [{"label": clean(t.get("label")), "detail": clean(t.get("subLabel")), "period": t.get("duration")}
                    for t in dig(reg, "summaryTiles", "tuples", default=[])],
        "total_records": reg.get("rowCount"),
        "data_source": dig(reg, "frontLayer", "subHeading"),
        "last_updated": dig(reg, "footer", "lastUpdated"),
        "scraped_records": len(reg_rows),
        "pages": extra.get("registry_pages"),
        "stats": {
            "from_date": dates[0] if dates else None,
            "to_date": dates[-1] if dates else None,
            "price_per_sqft_min": psfs[0] if psfs else None,
            "price_per_sqft_median": psfs[len(psfs) // 2] if psfs else None,
            "price_per_sqft_max": psfs[-1] if psfs else None,
        } if reg_rows else None,
        # check: ok = price/area matches price_per_sqft within 3%; repaired = fixed a misread '₹';
        #        mismatch = OCR value likely wrong, review; unverified = a value was missing
        "quality": {"method": reg_rows[0].get("source") if reg_rows else None, "checks": checks},
        "rows": reg_rows,
        "preview_image": extra.get("registry_preview_image"),   # only set when OCR is unavailable
    }

    # ---------------------------------------------------------------- §4.9 Community
    rt = reviews.get("ratingTab") or dig(s, "ratings", "ratingTab") or {}
    community = {
        "overall_rating": rt.get("overall"),
        "total_reviews": rt.get("totalCount"),
        "distribution": {str(c.get("rating")): c.get("count") for c in rt.get("counts", [])},
        "parameters": [{"key": t.get("identifier"), "name": t.get("filterTitle") or t.get("title"), "rating": t.get("rating")}
                       for t in dig(reviews, "ratingsByFeature", "tuples", default=dig(s, "ratings", "ratingsByFeature", "tuples", default=[]))],
        "positive_tags": dig(reviews, "tags", 0, "tagsCountMap"),
        "negative_tags": dig(reviews, "tags", 1, "tagsCountMap"),
        "positive_share_pct": reviews.get("posTagsPercent"),
        "summary": {
            "pros": [{"text": p.get("text"), "mentions": p.get("count")} for p in dig(reviews, "insightsData", "pros", default=[])],
            "cons": [{"text": p.get("text"), "mentions": p.get("count")} for p in dig(reviews, "insightsData", "cons", default=[])],
        },
        "reviews": [{
            "id": r.get("id"), "author": r.get("postedBy"), "author_type": r.get("discriminator"),
            "posted": r.get("postedAt"), "rating": r.get("ratings"), "stay_duration": r.get("timeDuration"),
            "sections": [{"title": t.get("title"), "text": clean(t.get("review")), "tags": t.get("tagList")} for t in r.get("tuples", [])],
        } for r in dig(reviews, "reviews", "tuples", default=[])],
        "all_reviews_url": abs_url(reviews.get("rnrLandingPageUrl")),
    }

    # ---------------------------------------------------------------- §4.10 Developer
    other = []
    for grp in dig(comps, "builderProjects", "data", "xidBuilder", default=[]):
        for p in grp.get("value") or []:
            other.append({"status": grp.get("label"), "name": p.get("NAME"), "locality": p.get("displayLabel"),
                          "price": p.get("displayPrice") or p.get("PRICE_DISP"),
                          "possession": p.get("secondaryDateLabel") or p.get("POSSESSION_DATE_FORMATTED"),
                          "rera": dig(p, "RERA_DETAILS", "REGISTRATION_NUMBER"), "image": p.get("IMAGE"),
                          "url": abs_url(p.get("PROJECT_LANDING_URL") or p.get("URL"))})
    developer = {
        "name": builder.get("name"),
        "logo": best_image(dig(builder, "logo", "variants")),
        "profile_url": builder.get("url"),
        "description": builder.get("description"),
        "other_projects": other,
    }

    # ---------------------------------------------------------------- §4.11 FAQs
    faqs = [{"question": t.get("question"), "answer": t.get("answer")} for t in dig(comps, "questionnaire", "tuples", default=[])]
    if not faqs:
        for blob in ld_json:
            if isinstance(blob, dict) and blob.get("@type") == "FAQPage":
                faqs = [{"question": q.get("name"), "answer": dig(q, "acceptedAnswer", "text")} for q in blob.get("mainEntity", [])]

    # ---------------------------------------------------------------- Extras
    media = {
        "images": [{"category": g.get("title"), "items": [{"name": t.get("name"), "alt": t.get("altTag"),
                                                           "url": best_image(t.get("variants")),
                                                           "thumb": dig(t, "variants", "SMALL")} for t in g.get("tuples", [])]}
                   for g in dig(comps, "media", "images", default=[])],
        "videos": [{"title": v.get("name"), "youtube_id": v.get("videoId"), "url": dig(v, "variants", "ORIGINAL"),
                    "thumb": dig(v, "variants", "SMALL"), "uploaded": v.get("uploadDate")}
                   for g in dig(comps, "media", "videos", default=[]) for v in g.get("tuples", [])],
    }
    similar = []
    for key in ("similarProjectRecommendations", "collaborativeProjectRecommendations"):
        for p in dig(comps, key, "data", "recommendations", default=[]):
            similar.append({"list": comps[key].get("heading"), "name": p.get("NAME"), "locality": p.get("displayLabel"),
                            "price": p.get("PRICE_DISP"), "price_per_sqft": to_number(p.get("PRICE_SQFT")),
                            "possession": p.get("POSSESSION_STATUS"), "rating": to_number(dig(p, "ratingsAndReviews", "overallRating")),
                            "url": abs_url(p.get("PROJECT_LANDING_URL"))})

    return {
        "meta": {
            "source": "99acres",
            "url": url,
            "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "project_id": basic.get("projectId"),
            "entity_id": basic.get("id"),
            "building_id": (loc.get("locationId") or "").split("_")[0] or None,
            "seo_title": dig(pd, "seoContent", "metaTitle"),
            "sections_status": extra.get("status", {}),
        },
        "hero": hero,                                  # §4.1
        "overview": overview,                          # §4.2
        "location": location,                          # §4.3
        "homes_in_project": homes,                     # §4.4
        "floor_plans": floor_plans,                    # §4.5
        "price_insights": price_insights,              # §4.6
        "amenities": amenities,                        # §4.7
        "specifications": specifications,              # §4.7
        "recent_transactions": transactions,           # §4.8
        "community": community,                        # §4.9
        "developer": developer,                        # §4.10
        "faqs": faqs,                                  # §4.11
        "extras": {
            "media": media,
            "banks_approved": [{"name": b.get("name"), "interest_rate_pct": to_number(b.get("roi"))} for b in dig(comps, "banks", "tuples", default=[])],
            "similar_projects": similar,
            "articles": [{"title": a.get("title"), "url": a.get("link"), "date": a.get("date")} for a in dig(comps, "articles", "articles", default=[])],
        },
    }


# ======================================================================================
# Selenium scraper
# ======================================================================================

JS_FETCH = """
const url = arguments[0], done = arguments[arguments.length - 1];
fetch(url, {credentials: 'include', headers: {'accept': 'application/json, text/plain, */*'}})
  .then(r => r.text().then(t => done({status: r.status, body: t})))
  .catch(e => done({status: 0, error: String(e)}));
"""

SCROLL_CLICK_COMPONENTS = ("SEARCH_RESALE_PROPERTIES,SEARCH_RENTAL_PROPERTIES,SEARCH_BUILDER_PROJECTS,"
                           "COLLABORATIVE_PROJECTS,SIMILAR_PROJECTS,RATINGS_AND_REVIEWS")


class NinetyNineAcresScraper:
    def __init__(self, headless: bool = True, timeout: int = 30, chrome_profile: str | None = None,
                 max_listing_pages: int = 20, delay: float = 1.0, registry_pages: int = 10):
        from selenium import webdriver

        opts = webdriver.ChromeOptions()
        if headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1440,1000")
        opts.add_argument("--disable-blink-features=AutomationControlled")
        opts.add_argument("--disable-notifications")
        opts.add_argument("--lang=en-IN")
        opts.add_experimental_option("excludeSwitches", ["enable-automation"])
        opts.add_experimental_option("useAutomationExtension", False)
        if chrome_profile:
            opts.add_argument(f"--user-data-dir={chrome_profile}")
        self.driver = webdriver.Chrome(options=opts)
        ver = self.driver.capabilities.get("browserVersion", "141.0.0.0")
        self.driver.execute_cdp_cmd("Network.setUserAgentOverride", {
            "userAgent": f"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{ver} Safari/537.36"})
        self.driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
            "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"})
        self.driver.set_page_load_timeout(timeout * 3)
        self.driver.set_script_timeout(timeout * 2)
        self.timeout = timeout
        self.headless = headless
        self.logged_in = bool(chrome_profile)
        self.max_listing_pages = max_listing_pages
        self.registry_pages = registry_pages      # 0 = all pages
        self.delay = delay

    def close(self):
        try:
            self.driver.quit()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ helpers
    def js(self, script: str, *args):
        return self.driver.execute_script(script, *args)

    def wait_for(self, predicate_js: str, timeout: float | None = None, poll: float = 0.4) -> bool:
        end = time.time() + (timeout or self.timeout)
        while time.time() < end:
            try:
                if self.js(predicate_js):
                    return True
            except Exception:  # noqa: BLE001
                pass
            time.sleep(poll)
        return False

    def fetch_json(self, path: str, params: dict | None = None) -> dict:
        """GET a same-origin JSON endpoint from inside the page (inherits cookies/session)."""
        url = path + ("?" + urlencode({k: (str(v).lower() if isinstance(v, bool) else v) for k, v in params.items()}) if params else "")
        for attempt in range(3):
            res = self.driver.execute_async_script(JS_FETCH, url)
            if res and res.get("status") == 200:
                try:
                    return json.loads(res["body"])
                except json.JSONDecodeError as e:
                    raise RuntimeError(f"Non-JSON response from {path}: {res['body'][:120]!r}") from e
            log.debug("fetch %s -> %s (attempt %d)", path, res and (res.get("status"), res.get("error")), attempt + 1)
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"{path} failed: {res and (res.get('status'), res.get('error'))}")

    # ------------------------------------------------------------------ main entry
    def scrape(self, url: str, out_dir: Path, save_raw: bool = True) -> dict:
        log.info("Opening %s", url)
        self.driver.get(url)
        if not self.wait_for("return !!window.__initialData__;"):
            raise RuntimeError("Page did not expose window.__initialData__ (blocked, captcha, or layout change)")
        html = self.driver.page_source
        initial = extract_initial_data(html)
        ld = extract_ld_json(html)
        comps = dig(initial, "projectDetailState", "pageData", "components", default={})
        basic = dig(initial, "projectDetailState", "pageData", "basicDetails", default={})
        log.info("Project: %s (%s)", basic.get("name"), basic.get("id"))

        raw: dict[str, Any] = {}
        extra: dict[str, Any] = {"status": {}}
        status = extra["status"]

        def section(name, fn):
            try:
                fn()
                status.setdefault(name, "ok")
            except Exception as e:  # noqa: BLE001 - one section must not kill the whole record
                log.warning("%s failed: %s", name, e)
                status[name] = f"error: {e}"

        # ---- floor plans + price trends (project-details, stage=SCROLL_CLICK)
        def project_details():
            data = self.fetch_json("/api-aggregator/discovery/v2/project-details", {
                "projectIds": basic["id"], "page": "PROJECT_DETAIL_PAGE", "platform": "DESKTOP",
                "stage": "SCROLL_CLICK", "crawlableComponents": SCROLL_CLICK_COMPONENTS})
            raw["project_details"] = data
            proj = dig(data, "projects", 0, default={})
            extra["project_details"] = proj
            pc = proj.get("components") or {}
            if pc.get("floorPlans"):
                extra["floor_plans"] = normalise_floor_plans_api(pc["floorPlans"])
                log.info("Floor plans: %d plans across %d configs", len(extra["floor_plans"]),
                         len(dig(pc, "floorPlans", "configurations", "tuples", default=[])))
            if pc.get("priceTrends"):
                extra["price_trends"] = normalise_price_trends_api(pc["priceTrends"])
                log.info("Price trends: %d quarterly points (project)",
                         len(dig(extra, "price_trends", "project_trend", 0, "quarterly", default=[])))
        section("project_details", project_details)

        # ---- registry transactions (rows arrive as PNG tables -> OCR, 10 rows per page)
        def registry():
            self._collect_registry(comps, out_dir, raw, extra, save_raw)
        if comps.get("registryTransactions"):
            section("registry", registry)

        # ---- every listing in the project: buy / rent / shared living (PG)
        def listings():
            base = dict(dig(comps, "resaleProperties", "params", default={}))
            if not base:
                bid = (basic.get("location", {}).get("locationId") or "").split("_")[0]
                base = {"platform": "DESKTOP", "algoType": "RESALE_RENTAL", "src": "RESALE_RENTAL_XID",
                        "building_id": bid, "city": basic.get("location", {}).get("cityId", "").split("_")[0],
                        "res_com": basic.get("resCom", "R"), "noxid": "Y"}
            for k in ("lazy", "configurations", "configurationRequired", "page_size"):
                base.pop(k, None)
            searches = {}
            for pref in ("S", "R", "P"):
                params = {**base, "preference": pref}
                if pref != "S":
                    params.pop("transact_type", None)
                searches[pref] = self._all_pages(params)
                log.info("Listings %s: %d of %s", pref, len(searches[pref]["listings"]), searches[pref]["first"].get("count"))
            extra["searches"] = searches
        section("listings", listings)

        # ---- DOM fallback for floor plans / price trends
        if not extra.get("floor_plans") or not extra.get("price_trends"):
            section("dom_fallback", lambda: self._dom_fallback(extra))

        if save_raw and raw:
            raw_dir = out_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / "initial_data.json").write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")
            for k, v in raw.items():
                (raw_dir / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")

        return build_record(initial, url, extra, ld)

    def _all_pages(self, params: dict) -> dict:
        first = self.fetch_json("/api-aggregator/discovery/srp/search", {**params, "page": 1})
        props = list(first.get("properties") or [])
        total = first.get("count") or 0
        seen = {p.get("PROP_ID") for p in props}
        page = 1
        while len(props) < total and page < self.max_listing_pages:
            page += 1
            time.sleep(self.delay)
            nxt = self.fetch_json("/api-aggregator/discovery/srp/search", {**params, "page": page}).get("properties") or []
            new = [p for p in nxt if p.get("PROP_ID") not in seen]
            if not new:
                break
            seen.update(p.get("PROP_ID") for p in new)
            props += new
        first = {k: v for k, v in first.items() if k in ("count", "facets", "metaTagInfo")}
        return {"first": first, "listings": props}

    def _collect_registry(self, comps: dict, out_dir: Path, raw: dict, extra: dict, save_raw: bool):
        """
        /registry-transactions?layer=DETAIL_LAYER&rt_limit=10&rt_page=N returns one page of the
        registry table as a PNG (99acres never sends these rows as JSON). Each page is OCR'd
        by registry_ocr. rt_limit is capped at 10 server-side; rt_page walks all pages.
        """
        from registry_ocr import OCRUnavailable, parse_registry_image

        api = dig(comps, "registryTransactions", "frontLayer", "api", default={})
        path = api.get("url") or "/registry-transactions"
        params = dict(api.get("params") or {})
        params.pop("excludes", None)
        params.update({"layer": "DETAIL_LAYER", "rt_limit": 10, "isLoggedIn": self.logged_in})

        img_dir = out_dir / "raw" / "registry_pages"
        rows: list[dict] = []
        page, total_pages = 1, 1
        while True:
            data = self.fetch_json(path, {**params, "rt_page": page})
            img = data.pop("imageUrl", "") or ""
            if page == 1:
                raw["registry"] = data
                extra["registry"] = data
            total_pages = dig(data, "registryTransaction", "detailLayer", "pagination", "totalPages", default=1)

            json_rows = self._registry_rows(data)
            if json_rows:                                   # logged-in sessions may get real JSON
                rows += [{**r, "page": page, "source": "json"} for r in json_rows]
            elif img.startswith("data:image"):
                png = base64.b64decode(img.split(",", 1)[1])
                if save_raw:
                    img_dir.mkdir(parents=True, exist_ok=True)
                    (img_dir / f"page_{page:03d}.png").write_bytes(png)
                try:
                    page_rows = parse_registry_image(png, page)
                except OCRUnavailable as e:
                    fallback = out_dir / "registry_preview.png"
                    fallback.parent.mkdir(parents=True, exist_ok=True)
                    fallback.write_bytes(png)
                    extra["registry_preview_image"] = str(fallback)
                    raise RuntimeError(f"registry rows need OCR: {e}") from e
                rows += [{**r, "source": "ocr"} for r in page_rows]
                log.info("Registry page %d/%d: %d rows (OCR)", page, total_pages, len(page_rows))
            else:
                log.warning("Registry page %d returned no table (rate limit?) - stopping", page)
                break

            if page >= total_pages or (self.registry_pages and page >= self.registry_pages):
                break
            page += 1
            time.sleep(self.delay)

        extra["registry_rows"] = rows
        extra["registry_pages"] = {"scraped": page, "total": total_pages}

    @staticmethod
    def _registry_rows(data: dict) -> list[dict]:
        """Logged-in responses may carry rows as JSON; collect any list of row-like dicts."""
        rows = []

        def walk(o):
            if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
                keys = {k.lower() for x in o[:3] for k in x}
                if any("date" in k for k in keys) and any("price" in k or "amount" in k for k in keys):
                    rows.extend(o)
                    return
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(data.get("registryTransaction") or data)
        return rows

    # ------------------------------------------------------------------ DOM fallback (visible browser only)
    def _dom_fallback(self, extra: dict):
        if self.headless:
            log.warning("DOM fallback under headless Chrome: 99acres does not hydrate widgets headless; "
                        "re-run with --show-browser if floor plans / price trends are missing.")
        from selenium.webdriver.common.by import By
        from selenium.webdriver.common.keys import Keys

        body = self.driver.find_element(By.TAG_NAME, "body")
        for _ in range(45):                      # real key events trigger the lazy loaders
            body.send_keys(Keys.PAGE_DOWN)
            time.sleep(0.35)
            if self.js("return !!document.getElementById('floorPlans') && !!document.getElementById('priceTrends');"):
                break

        if not extra.get("floor_plans") and self.js("return !!document.getElementById('floorPlans');"):
            chips = "#floorPlans [class*='tags-and-chips__textOnly']"
            labels = self.js(f"return [...document.querySelectorAll(\"{chips}\")].map(e=>e.textContent.trim());") or [None]
            plans = []
            for i, label in enumerate(labels):
                if label is not None:
                    self.js(f"const t=document.querySelectorAll(\"{chips}\")[arguments[0]]; t.scrollIntoView({{block:'center'}}); t.click();", i)
                    time.sleep(1.2)
                html = self.js("return document.getElementById('floorPlans').outerHTML;")
                plans += parse_floor_plan_cards(html, label)
            extra["floor_plans"] = plans
            log.info("DOM floor plans: %d", len(plans))

        if not extra.get("price_trends") and self.js("return !!document.getElementById('priceTrends');"):
            html = self.js("return document.getElementById('priceTrends').outerHTML;")
            extra["price_trends"] = {**parse_price_trends_dom(html), "source": "dom"}


# ======================================================================================
# Offline mode (saved page HTML, e.g. web_struct.txt)
# ======================================================================================


def scrape_saved_html(path: Path, url: str | None) -> dict:
    html = path.read_text(encoding="utf-8", errors="ignore")
    initial = extract_initial_data(html)
    soup = BeautifulSoup(html[: html.find("window.__initialData__")], "html.parser")
    extra: dict[str, Any] = {"status": {"mode": "offline: floor plans only for the BHK tab open when the page was saved"}}
    fp = soup.find(id="floorPlans")
    if fp:
        active = fp.find(class_=_cls("tags-and-chips__active"))
        extra["floor_plans"] = parse_floor_plan_cards(str(fp), clean(active.get_text()) if active else None)
    pt = soup.find(id="priceTrends")
    if pt:
        extra["price_trends"] = {**parse_price_trends_dom(str(pt)), "source": "dom"}
    url = url or abs_url(dig(initial, "projectDetailState", "pageData", "components", "breadCrumb", "details", "xid", "url")) or ""
    return build_record(initial, url, extra, extract_ld_json(html))


# ======================================================================================
# CLI
# ======================================================================================


def slug_from_url(url: str) -> str:
    m = re.search(r"99acres\.com/([^/?#]+)", url or "")
    return (m.group(1) if m else "project")[:100]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scrape 99acres project pages, redraw the floor plans, rewrite the description and build "
                    "Homish upload bundles (folder + zip) - several projects at once.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Output per project: output/<key>/bundle/ (upload this folder) and output/final_output/<key>.zip "
               "(or upload this zip; every project's zip is collected in final_output/). "
               "Caches live in output/<key>/work/.")
    ap.add_argument("urls", nargs="*", help="99acres project URLs (…-npxid-r1234)")
    ap.add_argument("--urls-file", "--csv", dest="urls_file", type=Path, action="append", default=[],
                    help="CSV with a 'Links' column (e.g. project_links/batches/bengaluru_tosif.csv) or a "
                         "text file with one URL per line; repeatable")
    ap.add_argument("--out", type=Path, default=Path("output"), help="output directory (default: ./output)")
    ap.add_argument("--config", help="path to enrich.config.toml")
    ap.add_argument("--workers", type=int, help="projects processed in parallel (default: [pipeline] workers)")
    ap.add_argument("--no-zip", action="store_true", help="only write the bundle folder, no .zip")
    ap.add_argument("--no-description", action="store_true",
                    help="skip the Vertex AI description rewrite (no Google Cloud call at all)")
    ap.add_argument("--reuse-scrape", action="store_true",
                    help="reuse work/project.scraped.json from an earlier run instead of opening 99acres again")
    ap.add_argument("--redo", action="store_true",
                    help="process every link again; by default projects finished by an earlier run are skipped "
                         "and interrupted ones continue from their saved scrape")
    ap.add_argument("--force", action="store_true", help="redraw every floor plan and rewrite the description again")
    ap.add_argument("--retry-checks", action="store_true", help="redraw floor plans that were flagged needs_check")
    ap.add_argument("--debug", action="store_true", help="write floor-plan stage overlays to work/debug/")
    ap.add_argument("--scrape-only", action="store_true",
                    help="only scrape: write output/<key>/work/project.scraped.json, no enrichment or bundle")
    ap.add_argument("--html", type=Path, help="parse a saved page HTML file instead of browsing (offline, scrape only)")
    ap.add_argument("--show-browser", action="store_true", help="run Chrome with a visible window")
    ap.add_argument("--chrome-profile", help="Chrome user-data-dir to reuse (log in to 99acres there once for "
                                             "registry rows); projects are then scraped one at a time")
    ap.add_argument("--max-listing-pages", type=int, default=20, help="max pages (25 listings each) per buy/rent/PG search")
    ap.add_argument("--registry-pages", type=int, default=10,
                    help="registry-transaction pages to fetch + OCR, 10 rows each, newest first (0 = all; default 10)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between paginated API calls")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(threadName)-10s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("selenium", "urllib3", "httpx", "httpcore", "google", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.html:
        record = scrape_saved_html(args.html, args.urls[0] if args.urls else None)
        target = args.out / slug_from_url(record["meta"]["url"]) / "work" / "project.offline.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("Wrote %s", target)
        return 0

    from homish_enrich.config import load_config
    from pipeline import Options, Pipeline, ProjectPaths, project_key, read_urls

    try:
        urls = read_urls(args.urls, args.urls_file)
    except FileNotFoundError as e:
        ap.error(str(e))
    if not urls:
        ap.error("give at least one URL, --csv FILE or --html FILE")
    log.info("%d unique link(s) from %s", len(urls), ", ".join(map(str, args.urls_file)) or "the command line")
    cfg = load_config(args.config)
    pcfg = cfg.get("pipeline", {})
    opts = Options(out=args.out, workers=args.workers or int(pcfg.get("workers", 2)),
                   download_workers=int(pcfg.get("download_workers", 4)),
                   zip=bool(pcfg.get("zip", True)) and not args.no_zip,
                   description=not args.no_description, reuse_scrape=args.reuse_scrape, force=args.force,
                   resume=not (args.redo or args.force or args.retry_checks),
                   retry_checks=args.retry_checks, debug=args.debug, show_browser=args.show_browser,
                   chrome_profile=args.chrome_profile, max_listing_pages=args.max_listing_pages,
                   registry_pages=args.registry_pages, delay=args.delay, timeout=args.timeout)
    pipe = Pipeline(cfg, opts)

    if args.scrape_only:
        failures = 0
        for url in urls:
            key = project_key(url)
            if not key:
                log.error("SKIP %s: not a 99acres project link", url)
                failures += 1
                continue
            paths = ProjectPaths(args.out, key)
            if opts.resume and paths.scraped.exists():
                log.info("[%s] already scraped - skipped (use --redo to scrape again)", key)
                continue
            try:
                pipe.scrape(url, paths)
                log.info("[%s] scraped -> %s", key, paths.scraped)
            except Exception as e:  # noqa: BLE001
                failures += 1
                log.error("FAILED %s: %s", url, e)
        return 1 if failures else 0

    try:
        results = pipe.run(urls)
    except KeyboardInterrupt:
        print("\nStopped. Every finished project is saved (bundle + zip). Run the same command again to "
              "continue; the projects still in progress finish first - press Ctrl+C again to drop them.")
        return 130
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
