"""
Description stage (plan §5): rewrite overview.description with Gemini 3.8 Flash.

The model gets ONLY a facts JSON built from project.json. Every number it writes must exist in
those facts, banned terms (other portals, URLs, phone numbers) are rejected, length is enforced.
On failure the original description is kept and the stage is marked needs_review.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from .config import Config
from .manifest import Manifest, description_key, now_iso

log = logging.getLogger("homish_enrich.description")

BANNED = [r"99\s*acres", r"magic\s*bricks", r"housing\.com", r"nobroker", r"square\s*yards", r"makaan",
          r"proptiger", r"https?://", r"www\.", r"\b(?:\+?91[\s-]?)?[6-9]\d{9}\b", r"@\w+\.\w+"]
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


class DescriptionOut(BaseModel):
    description: str = Field(description="Project description, 120-180 words, 1-2 paragraphs")
    short_description: str = Field(description="One sentence, at most 160 characters, for cards and meta tags")
    highlights: list[str] = Field(description="Up to 5 short factual highlights, each under 10 words")


SYSTEM = """You write project descriptions for Homish, an Indian property platform.
Voice: clear, factual, warm and helpful. No hype, no exclamation marks, Indian English spelling.
Rules:
- Use ONLY the facts in the FACTS JSON. Never add numbers, distances, prices, dates or amenities that are not in it.
- Write every number exactly as it appears in FACTS (commas allowed).
- Do not mention any property portal, website, phone number, email or URL.
- No superlatives ("best", "finest", "most luxurious") unless a fact supports them.
- Do not copy sentences from REFERENCE_TEXT; it is background only and may contain claims you must not use.
- {price_rule}
- description: {min_words}-{max_words} words. short_description: one sentence, max 160 characters. highlights: max 5."""


def build_facts(record: dict, include_prices: bool = True) -> dict[str, Any]:
    h, o, loc = record.get("hero", {}), record.get("overview", {}), record.get("location", {})
    am, com = record.get("amenities", {}), record.get("community", {})
    amenities = [i for g in am.get("groups", []) for i in g.get("items", [])]
    amenities.sort(key=lambda i: not i.get("premium"))
    nearby = sorted([n for n in loc.get("nearby", []) if n.get("distance_km") is not None],
                    key=lambda n: n["distance_km"])[:6]
    configs = []
    for c in o.get("configurations", []):
        item = {"configuration": f"{c.get('label')} {c.get('property_type') or ''}".strip(),
                "area": c.get("area_label"), "area_type": c.get("area_type")}
        if include_prices:
            item["price"] = c.get("price_label")
        configs.append(item)
    facts = {
        "project_name": h.get("project_name"), "builder": h.get("builder"),
        "locality": h.get("locality"), "city": h.get("city"), "address": h.get("address"),
        "status": h.get("construction_status"), "possession": h.get("possession"),
        "total_units": o.get("total_units"), "towers": o.get("towers"), "floors": o.get("floors"),
        "project_area": o.get("project_area"), "open_area_percent": o.get("open_area_pct"),
        "configurations": configs,
        "amenities": [a["name"] for a in amenities[:14]],
        "key_highlights": h.get("key_highlights") or [],
        "nearby": [{"name": n.get("name"), "type": n.get("category"), "distance": n.get("distance")} for n in nearby],
        "resident_rating": {"overall_out_of_5": com.get("overall_rating"), "reviews": com.get("total_reviews")}
                           if com.get("overall_rating") else None,
        "residents_like": list((com.get("positive_tags") or {}).keys())[:5],
    }
    if include_prices and (h.get("price_range") or {}).get("label"):
        facts["price_range"] = f"₹{h['price_range']['label']} {h['price_range'].get('note') or ''}".strip()
    return {k: v for k, v in facts.items() if v not in (None, [], "")}


def _norm_num(s: str) -> str:
    s = s.replace(",", "")
    return s.rstrip("0").rstrip(".") if "." in s else s


def fact_numbers(facts: dict) -> set[str]:
    return {_norm_num(m) for m in _NUM.findall(json.dumps(facts, ensure_ascii=False))}


def fact_check(out: dict, facts: dict, cfg: Config) -> list[str]:
    d = cfg.description
    problems = []
    allowed = fact_numbers(facts)
    text = " ".join([out.get("description", ""), out.get("short_description", ""), *out.get("highlights", [])])
    unknown = sorted({m for m in (_norm_num(x) for x in _NUM.findall(text)) if m not in allowed})
    if unknown:
        problems.append(f"numbers not in FACTS: {', '.join(unknown)}")
    for pat in BANNED:
        if re.search(pat, text, re.I):
            problems.append(f"banned content matched /{pat}/")
    words = len(out.get("description", "").split())
    if not d["min_words"] <= words <= d["max_words"]:
        problems.append(f"description has {words} words, needs {d['min_words']}-{d['max_words']}")
    if len(out.get("short_description", "")) > 160:
        problems.append("short_description longer than 160 characters")
    if len(out.get("highlights", [])) > 5:
        problems.append("more than 5 highlights")
    return problems


class DescriptionStage:
    def __init__(self, cfg: Config, record: dict, manifest: Manifest, vertex=None, force: bool = False):
        self.cfg, self.record, self.manifest, self.vertex, self.force = cfg, record, manifest, vertex, force
        self.d = cfg.description
        self.model = cfg.models["text_model"]
        self.facts = build_facts(record, self.d["include_prices"])
        facts_sha = hashlib.sha256(json.dumps(self.facts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.key = description_key(facts_sha)

    def is_cached(self) -> bool:
        return bool(self.manifest.cached(self.key, prompt_version=self.d["prompt_version"], model=self.model,
                                         statuses=("published", "needs_review"))) and not self.force

    def run(self) -> dict[str, Any]:
        entry = None if self.force else self.manifest.cached(
            self.key, prompt_version=self.d["prompt_version"], model=self.model, statuses=("published", "needs_review"))
        cached = entry is not None
        if not entry:
            entry = self._generate()
            self.manifest.put(self.key, entry)
        self._apply(entry)
        return {"status": entry["status"], "cached": cached, "problems": entry.get("problems", [])}

    def _generate(self) -> dict:
        if self.vertex is None:
            raise RuntimeError("Vertex not configured")
        original = (self.record.get("overview") or {}).get("description") or ""
        system = SYSTEM.format(min_words=self.d["min_words"], max_words=self.d["max_words"],
                               price_rule="Prices may be mentioned only as given in FACTS." if self.d["include_prices"]
                               else "Do not mention prices.")
        feedback: list[str] = []
        out, problems = {}, []
        for attempt in range(1, self.d["max_attempts"] + 1):
            user = (f"FACTS:\n{json.dumps(self.facts, indent=1, ensure_ascii=False)}\n\n"
                    f"REFERENCE_TEXT (background only, do not copy):\n{original[:2500]}\n\n"
                    "Write the Homish description now.")
            if feedback:
                user += "\n\nYOUR PREVIOUS ANSWER WAS REJECTED. Fix: " + "; ".join(feedback)
            out = self.vertex.generate_json([user], schema=DescriptionOut, system=system,
                                            temperature=self.d["temperature"])
            problems = fact_check(out, self.facts, self.cfg)
            log.info("description attempt %d: %s", attempt, "pass" if not problems else "; ".join(problems))
            if not problems:
                break
            feedback = problems
        return {"status": "published" if not problems else "needs_review", "model": self.model,
                "prompt_version": self.d["prompt_version"], "output": out, "problems": problems,
                "created_at": now_iso()}

    def _apply(self, entry: dict):
        ov = self.record.setdefault("overview", {})
        original = ov.get("description")
        ov["description_source"] = {"text": original, "origin": "99acres"}
        meta = {"model": entry["model"], "prompt_version": entry["prompt_version"],
                "generated_at": entry.get("created_at"),
                "fact_check": "pass" if entry["status"] == "published" else "fail",
                "problems": entry.get("problems", [])}
        ov["description_meta"] = meta
        if entry["status"] == "published":
            out = entry["output"]
            ov["description"] = out["description"]
            ov["short_description"] = out.get("short_description")
            ov["highlights"] = out.get("highlights", [])
        # on needs_review the original description stays in place
