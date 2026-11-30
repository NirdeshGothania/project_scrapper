"""
Floor-plan stage (plan §4): for every floor_plans.plans[*].images_2d[*]

[floorplans] engine = "cv" (PLAN_cv_floorplan_redraw.md, no generative AI, no API calls):
  download (cached) -> homish_enrich.cv.redraw: colour layers -> walls / windows / doors / rooms
  -> OCR text (voting + lexicon + feet/inch grammar + scale check) -> vector scene -> PNG + SVG
  -> deterministic QA -> info strip + watermark (Pillow) -> upload -> manifest + project.homish.json
  Plans that fail QA go to review/<key>/ with debug overlays and an editable scene.json;
  after a person corrects it ("reviewed": true), `enrich.py --rerender` publishes it.

[floorplans] engine = "vertex" (PLAN_vertex_enrichment.md):
  download (cached) -> plan spec (text model reads every room + dimension, cached)
  -> pre-check (drawing vs listing) -> redraw (image model chain, style reference + checklist)
  -> QA (OCR vs spec, vision review, plan details) -> info strip + watermark (Pillow)
  -> upload to GCS -> manifest + project.homish.json

Only images that pass QA are published. Failures go to output/<slug>/review/<key>/ with reasons.
The 99acres original is never published with the Homish mark on it.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .config import Config
from .gcp import AccessError, GenerationError, image_mime, nearest_aspect_ratio
from .manifest import Manifest, floorplan_key, now_iso, spec_key
from .plan_context import alt_text, build_plan_context, caption, file_slug, strip_lines, unit_spec
from .qa import brand_words, ocr_tokens, plan_details_check, text_check, vision_check
from .spec import SPEC_VERSION, checklist, extract_spec, precheck
from .storage import object_name
from .watermark import compose, compose_svg

log = logging.getLogger("homish_enrich.floorplans")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36")
EXT = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}

# ----------------------------------------------------------------------------------------------- prompt
# The approved look is the 1,359 sq.ft Type C1 redraw (assets/floorplan_style/). The STYLE block
# describes it in words; with style_reference = true the image model also sees that pair.
PROMPT = """You are redrawing a residential apartment floor plan for Homish, an Indian property platform.
{images_note}
TASK: redraw the PLAN TO REDRAW as a clean, modern, flat 2D architectural floor plan.

STYLE (the Homish house style{style_suffix}):
- pure white background; the plan centred with an even white margin; no frame, border or legend
- walls: solid dark charcoal (#2B2B2B) with crisp straight edges; outer walls thicker than inner walls
- room floors: flat very light warm grey (#F2F2F0); balconies, utility and shafts: light grey with a thin outline
- doors: a thin Homish-green (#12B981) door leaf with a quarter-circle swing, at the same position and
  opening direction as the original
- windows: thin light-grey double lines in the wall, at the same positions as the original
- furniture and fixtures (beds with pillows, sofas, dining table and chairs, wardrobes, kitchen counter with
  sink and hob, WC, wash basin, shower): simple flat light-grey line icons, only where the original has them
- text: dark grey, uppercase, clean sans-serif; room name on one line and its dimension directly below,
  centred in the room and horizontal (vertical only where the original writes it vertically in a narrow space)
- keep the red entrance triangle and the north arrow if the original has them
- no 3D, perspective, shadows, gradients, texture, hatching or photographic effects

CONTENT (copy from the PLAN TO REDRAW, never from the example):
- every wall, door, window, opening, shaft and room in the same position and proportion
- every room label and dimension exactly as written, character for character - keep abbreviations
  and punctuation such as "TOI.", "BED RM-2", "WD BAL", 12'0"X14'0"
{checklist}
- REMOVE: logos, watermarks, website names, phone numbers, builder names, titles (e.g. "2 BED ROOM"),
  unit-type captions (e.g. "Level 2 Type C1"), area boxes (e.g. "SALEABLE AREA 1,359 SQFT"), scanning noise
- do not add any text other than room labels and dimensions: no title, area, price or caption
  (Homish adds the unit details separately)
- never invent rooms, dimensions or text; if something is unreadable, leave it out rather than guess

UNIT DETAILS (use these to read the plan correctly; they describe this exact unit):
- Project: {project}, {locality}
- Configuration: {config}
- Bedrooms: {bedrooms}
- Toilets: {toilets}
- Additional rooms: {extras}
- Total area: {area_label} ({area_secondary_label}), {area_type}

The redrawn plan must show exactly {bedrooms} bedrooms{toilets_clause}{extras_clause}.
If the original appears to differ from these details, follow the ORIGINAL drawing and do not add or remove rooms.
"""

IMAGES_NOTE = """
IMAGES YOU ARE GIVEN:
1. EXAMPLE ORIGINAL - a different apartment, shown only to explain the task
2. EXAMPLE HOMISH REDRAW - the approved Homish redraw of that example: copy its STYLE exactly
3. PLAN TO REDRAW - the plan you must redraw: copy its CONTENT exactly
Never copy rooms, labels, dimensions or layout from the example into the new plan.
"""


def build_prompt(ctx: dict, feedback: list[str] | None = None, spec: dict | None = None,
                 style_reference: bool = False) -> str:
    extras = ctx.get("extras") or []
    extras_clause = ""
    if extras:
        named = [f"a {e}" for e in extras]
        extras_clause = ", plus " + (" and ".join(named) if len(named) <= 2 else ", ".join(named[:-1]) + " and " + named[-1])
    cl = checklist(spec)
    prompt = PROMPT.format(
        images_note=IMAGES_NOTE if style_reference else "",
        style_suffix=" - match the EXAMPLE HOMISH REDRAW" if style_reference else "",
        checklist=("- " + cl) if cl else "",
        project=ctx.get("project") or "", locality=ctx.get("locality") or "",
        config=ctx.get("config") or ctx.get("label"), bedrooms=ctx.get("bedrooms"),
        toilets=ctx["toilets"] if ctx.get("toilets") is not None else "not specified",
        extras=", ".join(extras) or "none listed",
        area_label=ctx.get("area_label") or "", area_secondary_label=ctx.get("area_secondary_label") or "",
        area_type=ctx.get("area_type") or "",
        toilets_clause=f", {ctx['toilets']} toilets" if ctx.get("toilets") is not None else "",
        extras_clause=extras_clause)
    if feedback:
        prompt += "\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix these problems:\n" + "\n".join(f"- {f}" for f in feedback[:10])
    return prompt


# ----------------------------------------------------------------------------------------------- io
def download(url: str, retries: int = 3) -> bytes:
    import requests

    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT, "Referer": "https://www.99acres.com/"}, timeout=30)
            if r.status_code == 200 and r.content:
                return r.content
            last = RuntimeError(f"HTTP {r.status_code}")
        except requests.RequestException as e:
            last = e
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"download failed for {url}: {last}")


_style_lock = threading.Lock()
_style_cache: dict[str, list] = {}


def load_style_reference(cfg: Config) -> list[tuple[str, bytes, str]]:
    """[(label, bytes, mime), ...] for the example pair, or [] when disabled / missing."""
    if not cfg.floorplans.get("style_reference"):
        return []
    folder = cfg.path(cfg.floorplans["style_reference_dir"])
    with _style_lock:
        if str(folder) not in _style_cache:
            orig, homish = folder / "original.png", folder / "homish.png"
            if orig.exists() and homish.exists():
                _style_cache[str(folder)] = [
                    ("EXAMPLE ORIGINAL (a different apartment - for the task only):", orig.read_bytes(), "image/png"),
                    ("EXAMPLE HOMISH REDRAW of that example (copy this STYLE):", homish.read_bytes(), "image/png")]
            else:
                log.warning("style reference missing in %s - run tools/make_style_reference.py; "
                            "continuing with the written style only", folder)
                _style_cache[str(folder)] = []
        return _style_cache[str(folder)]


def iter_images(record: dict):
    """Yield (plan_index, image_index, plan, image) for every 2D plan image."""
    for pi, plan in enumerate(record.get("floor_plans", {}).get("plans", [])):
        for ii, img in enumerate(plan.get("images_2d") or []):
            if img.get("url"):
                yield pi, ii, plan, img


class FloorPlanStage:
    def __init__(self, cfg: Config, record: dict, out_dir: Path, manifest: Manifest,
                 vertex=None, uploader=None, force: bool = False, retry_review: bool = False):
        self.cfg, self.record, self.out_dir, self.manifest = cfg, record, out_dir, manifest
        self.vertex, self.uploader = vertex, uploader
        self.force, self.retry_review = force, retry_review
        self.fp = cfg.floorplans
        self.pv = self.fp["prompt_version"]
        self.engine = self.fp.get("engine", "vertex")
        if self.engine == "cv":
            from .cv import ENGINE_VERSION
            self.models: list[str] = [ENGINE_VERSION]
        elif self.engine == "vertex":
            self.models = list(cfg.models["image_models"])
        else:
            raise ValueError(f'[floorplans] engine must be "cv" or "vertex", not {self.engine!r}')
        self.text_model = cfg.models["text_model"]
        self.project_id = str(record.get("meta", {}).get("project_id") or "unknown")
        self.brands = brand_words(record.get("hero", {}).get("builder"))

    def context(self, plan, img) -> dict:
        return build_plan_context(plan, img, self.record, include_status=self.fp["include_status_in_strip"])

    # ------------------------------------------------------------------ cache rules
    def _accept(self, e: dict | None, statuses) -> bool:
        """Is this manifest entry still good? Current prompt + one of our models, or an older
        *published* image from a version/model listed in keep_published_*."""
        if not e or self.force:
            return False
        pv, st, m = e.get("prompt_version"), e.get("status"), e.get("model")
        if pv == self.pv and m in self.models and st in statuses:
            return True
        return (st == "published" and pv in (self.pv, *self.fp.get("keep_published_prompt_versions", []))
                and m in (*self.models, *self.fp.get("keep_published_models", [])))

    def _statuses(self):
        return ("published",) if self.retry_review else ("published", "needs_review")

    # ------------------------------------------------------------------ dry run
    def plan_dry_run(self) -> dict[str, Any]:
        jobs = []
        spec_calls = 0
        for pi, ii, plan, img in iter_images(self.record):
            ctx = self.context(plan, img)
            ok = [e for e in self.manifest.by_source_url(img["url"]) if self._accept(e, ("published", "needs_review"))]
            e = ok[0] if ok else None
            status = e["status"] if e else "new"
            if status == "needs_review" and self.retry_review:
                status = "retry"
            if self.force:
                status = "forced"
            if self.engine == "vertex" and status in ("new", "retry", "forced") and self.fp.get("extract_spec") and (
                    self.force or not self.manifest.by_source_url(img["url"], prefix="spec:")):
                spec_calls += 1
            jobs.append({"plan_id": plan.get("id"), "label": ctx["label"], "area": ctx.get("area_label"),
                         "status": status, "model": (e or {}).get("model"), "warnings": ctx["warnings"]})
        todo = [j for j in jobs if j["status"] in ("new", "retry", "forced")]
        n = self.fp["max_attempts"] if self.engine == "vertex" else 0
        if self.engine == "cv":                      # deterministic, local: no model calls at all
            return {"images": len(jobs), "to_generate": len(todo), "cached": len(jobs) - len(todo),
                    "image_models": self.models, "engine": "cv",
                    "estimated_calls": {"image_min": 0, "image_max": 0, "text_min": 0, "text_max": 0},
                    "jobs": jobs}
        return {"images": len(jobs), "to_generate": len(todo), "cached": len(jobs) - len(todo),
                "image_models": self.models,
                "estimated_calls": {"image_min": len(todo), "image_max": len(todo) * n,
                                    "text_min": len(todo) + spec_calls, "text_max": len(todo) * n + spec_calls},
                "jobs": jobs}

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        jobs = list(iter_images(self.record))
        results: dict[tuple[int, int], dict] = {}
        access_error: AccessError | None = None
        with ThreadPoolExecutor(max_workers=max(1, self.fp["concurrency"])) as pool:
            futs = {pool.submit(self._process, plan, img): (pi, ii) for pi, ii, plan, img in jobs}
            for fut in as_completed(futs):
                pi, ii = futs[fut]
                try:
                    results[(pi, ii)] = fut.result()
                except AccessError as e:
                    # no image model (or the text model) is usable: stop queueing more images, report once
                    if access_error is None:
                        access_error = e
                        for f in futs:
                            f.cancel()
                        log.error("Stopping floor plans - %s", e)
                    results[(pi, ii)] = self._error_result(e)
                except CancelledError:
                    results[(pi, ii)] = self._error_result(access_error or RuntimeError("cancelled"))
                except Exception as e:  # noqa: BLE001 - one image must not stop the project
                    log.error("floor plan %s/%s failed: %s: %s", pi, ii, type(e).__name__, str(e)[:300])
                    log.debug("traceback", exc_info=True)
                    results[(pi, ii)] = self._error_result(e)
        out = self._apply(jobs, results)
        if access_error is not None:
            out["stopped"] = str(access_error)
        return out

    @staticmethod
    def _error_result(e: BaseException) -> dict:
        return {"entry": {"status": "error", "reasons": [f"{type(e).__name__}: {str(e)[:300]}"]},
                "ctx": None, "cached": False}

    def _source(self, url: str) -> bytes:
        """Download the original once; later runs read it from output/<slug>/raw/floorplan_src/."""
        if not self.fp.get("cache_sources", True):
            return download(url)
        folder = self.out_dir / "raw" / "floorplan_src"
        stem = hashlib.sha1(url.encode()).hexdigest()[:16]
        hit = next(iter(folder.glob(f"{stem}.*")), None) if folder.exists() else None
        if hit:
            return hit.read_bytes()
        data = download(url)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stem}.{EXT.get(image_mime(data), 'img')}").write_bytes(data)
        return data

    def _spec(self, src: bytes, sha: str, url: str) -> dict | None:
        if not self.fp.get("extract_spec", True):
            return None
        key = spec_key(sha)
        e = self.manifest.get(key)
        if e and not self.force and e.get("spec_version") == SPEC_VERSION and e.get("model") == self.text_model:
            return e["spec"]
        try:
            spec = extract_spec(self.vertex, src, self.fp.get("ocr_upscale", 2.0))
        except AccessError:
            raise
        except Exception as ex:  # noqa: BLE001 - the spec helps but is not required
            log.warning("plan spec failed (%s: %s) - continuing without it", type(ex).__name__, str(ex)[:200])
            return None
        self.manifest.put(key, {"source_url": url, "source_sha256": sha, "spec_version": SPEC_VERSION,
                                "model": self.text_model, "spec": spec, "created_at": now_iso()})
        log.info("spec    %d rooms, %d bedrooms, %d toilets", len(spec.get("rooms") or []),
                 spec.get("bedrooms") or 0, spec.get("toilets") or 0)
        return spec

    def _process(self, plan: dict, img: dict) -> dict:
        ctx = self.context(plan, img)
        src = self._source(img["url"])
        sha = hashlib.sha256(src).hexdigest()
        key = floorplan_key(plan.get("id") or "plan", sha)
        cached = self.manifest.get(key)
        if self._accept(cached, self._statuses()):
            log.info("cached  %-45s %s (%s)", ctx["label"][:45], cached["status"], cached.get("model"))
            return {"entry": cached, "ctx": ctx, "cached": True}

        if self.engine == "cv":
            if self.uploader is None:
                raise RuntimeError("uploader not configured")
            return self._process_cv(plan, img, ctx, src, sha, key)
        if self.vertex is None or self.uploader is None:
            raise RuntimeError("Vertex / uploader not configured")
        mime = image_mime(src)
        from PIL import Image
        w, h = Image.open(io.BytesIO(src)).size
        aspect = nearest_aspect_ratio(w, h)
        orig_ocr = ocr_tokens(src, self.brands, upscale=self.fp.get("ocr_upscale", 1.0))
        spec = self._spec(src, sha, img["url"])

        entry: dict[str, Any] = {
            "plan_id": plan.get("id"), "source_url": img["url"], "source_sha256": sha,
            "prompt_version": self.pv, "model": None, "attempts": 0, "qa": None,
            "status": "needs_review", "reasons": [], "created_at": now_iso(),
        }
        mismatch = precheck(spec, ctx)
        if mismatch:
            # the 99acres label disagrees with its own drawing - a person must decide; no image is paid for
            entry.update({"model": self.models[0], "reasons": ["source_details_mismatch", *mismatch]})
            self._write_review(key, src, mime, [], ctx, entry, spec)
            self.manifest.put(key, entry)
            return {"entry": entry, "ctx": ctx, "cached": False}

        refs = load_style_reference(self.cfg)
        feedback: list[str] = []
        attempts: list[dict] = []
        passed: dict | None = None
        status, reasons = "needs_review", []
        for n in range(1, self.fp["max_attempts"] + 1):
            prompt = build_prompt(ctx, feedback, spec, style_reference=bool(refs))
            try:
                res = self.vertex.edit_image(src, mime, prompt, aspect, references=refs)
            except GenerationError as e:
                attempts.append({"attempt": n, "error": str(e)})
                feedback = [f"no usable image was returned ({e})"]
                continue
            new, used = (res.data, res.model) if hasattr(res, "data") else (res, self.models[0])
            new_ocr = ocr_tokens(new, self.brands)
            t = text_check(orig_ocr, new_ocr, self.cfg, spec)
            v = vision_check(self.vertex, (src, mime), (new, image_mime(new)), ctx)
            d = plan_details_check(v, new_ocr, ctx, self.cfg)
            attempts.append({"attempt": n, "image": new, "model": used, "text": t, "vision": v, "details": d})
            log.info("attempt %d %-45s %s text=%s vision=%s details=%s", n, ctx["label"][:45], used,
                     t["pass"], v["pass"], d["pass"])
            if d["source_mismatch"]:
                status, reasons = "needs_review", ["source_details_mismatch", *d["source_mismatch"]]
                break
            if t["pass"] and v["pass"] and d["pass"]:
                status, reasons, passed = "published", [], attempts[-1]
                break
            feedback = t["reasons"] + v["reasons"] + d["reasons"]
            reasons = feedback

        last = next((a for a in reversed(attempts) if "text" in a), None)
        entry.update({
            "model": (passed or last or {}).get("model") or self.models[0],
            "attempts": len(attempts), "status": status, "reasons": reasons,
            "qa": {"ocr_match": last["text"]["ocr_match"] if last else None,
                   "dims_reference": last["text"].get("dims_reference") if last else None,
                   "text": "pass" if last and last["text"]["pass"] else "fail",
                   "vision": "pass" if last and last["vision"]["pass"] else "fail",
                   "plan_details": "pass" if last and last["details"]["pass"] else "fail",
                   "bedrooms": last["details"]["bedrooms"] if last else None,
                   "toilets": last["details"]["toilets"] if last else None,
                   "extras_found": last["details"]["extras_found"] if last else None},
            "style_reference": bool(refs), "spec_rooms": len((spec or {}).get("rooms") or []) or None,
        })
        if status == "published" and passed is not None:
            self._publish(entry, ctx, passed["image"], sha)
        else:
            self._write_review(key, src, mime, attempts, ctx, entry, spec)
        self.manifest.put(key, entry)
        return {"entry": entry, "ctx": ctx, "cached": False}

    # ------------------------------------------------------------------ cv engine
    def _process_cv(self, plan: dict, img: dict, ctx: dict, src: bytes, sha: str, key: str) -> dict:
        from .cv import redraw

        res = redraw(src, ctx, self.cfg, builder=self.record.get("hero", {}).get("builder"),
                     brands=self.brands, debug=True)
        q = res.qa
        entry: dict[str, Any] = {
            "plan_id": plan.get("id"), "source_url": img["url"], "source_sha256": sha,
            "prompt_version": self.pv, "model": res.model, "engine": "cv", "profile": res.profile,
            "mode": res.scene.mode, "attempts": 1, "seconds": res.seconds, "created_at": now_iso(),
            "spec_rooms": len(res.spec.get("rooms") or []) or None, "qa": self._cv_qa(q),
        }
        if q["source_mismatch"]:
            entry.update(status="needs_review", reasons=["source_details_mismatch", *q["source_mismatch"]])
        elif q["pass"]:
            entry.update(status="published", reasons=[])
        else:
            entry.update(status="needs_review", reasons=list(q["reasons"]))
        log.info("cv      %-45s %s %s %.1fs", ctx["label"][:45], entry["status"], res.scene.mode, res.seconds)
        if entry["status"] == "published":
            self._publish(entry, ctx, res.png, sha, svg=res.svg, scene=res.scene)
            if self.cfg.cv.get("debug"):
                self._write_cv_review(key, src, res, ctx, entry, folder_name="debug")
        else:
            self._write_cv_review(key, src, res, ctx, entry)
        self.manifest.put(key, entry)
        return {"entry": entry, "ctx": ctx, "cached": False}

    @staticmethod
    def _cv_qa(q: dict) -> dict:
        m = q["metrics"]
        return {"ocr_match": m.get("round_trip"), "dims_reference": "geometry",
                "text": "pass" if not m.get("text_low_conf") and not m.get("dims_geometry_mismatch") else "fail",
                "vision": None, "plan_details": "fail" if q["source_mismatch"] else "pass",
                "bedrooms": q["bedrooms"], "toilets": q["toilets"], "extras_found": q["extras_found"],
                "metrics": m}

    def _write_cv_review(self, key: str, src: bytes, res, ctx: dict, entry: dict, folder_name: str = "review"):
        from .cv import debug as dbg

        folder = self.out_dir / folder_name / key.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"original.{EXT.get(image_mime(src), 'img')}").write_bytes(src)
        self._write_renders(folder, res, ctx)
        (folder / "scene.json").write_text(res.scene.to_json(), encoding="utf-8")
        if res.debug:
            dbg.write(folder / "debug", res.debug)
        (folder / "qa.json").write_text(json.dumps(
            {"plan_context": ctx, "spec": res.spec, "entry": entry, "qa": {k: v for k, v in res.qa.items() if k != "spec"},
             "how_to_fix": "Correct labels/dimensions in scene.json (or set \"verified\": true on a text item), set "
                           "\"reviewed\": true at the top, then run: python enrich.py <project.json> --rerender"},
            indent=2, ensure_ascii=False, default=list), encoding="utf-8")
        if folder_name == "review":
            entry["review_dir"] = str(folder)
            log.warning("needs_review %s -> %s (%s)", ctx["label"], folder, "; ".join(entry["reasons"][:3]))

    def rerender(self) -> dict[str, Any]:
        """Publish reviewed scenes: review/<key>/scene.json with "reviewed": true (or verified text) is
        rendered again - no detection - and published when the QA passes."""
        from .cv import Scene, rerender

        jobs = list(iter_images(self.record))
        results: dict[tuple[int, int], dict] = {}
        for pi, ii, plan, img in jobs:
            ctx = self.context(plan, img)
            entries = [e for e in self.manifest.by_source_url(img["url"]) if e.get("status")]
            e = entries[0] if entries else None
            if not e:
                continue
            key = floorplan_key(plan.get("id") or "plan", e["source_sha256"])
            scene_path = Path(e.get("review_dir") or self.out_dir / "review" / key.replace(":", "_")) / "scene.json"
            if e.get("status") != "needs_review" or not scene_path.exists():
                results[(pi, ii)] = {"entry": e, "ctx": ctx, "cached": True}
                continue
            scene = Scene.from_json(scene_path.read_text(encoding="utf-8"))
            if not (scene.reviewed or any(t.verified for t in scene.texts)):
                results[(pi, ii)] = {"entry": e, "ctx": ctx, "cached": True}
                continue
            src = self._source(img["url"])
            res = rerender(scene, ctx, self.cfg, src=src, brands=self.brands)
            entry = dict(e, qa=self._cv_qa(res.qa), reviewed=True, updated_from="scene.json")
            self._write_renders(scene_path.parent, res, ctx)
            if res.qa["pass"] or (scene.reviewed and not res.qa["source_mismatch"]):
                # a person signed the scene off: the scene-only checks that remain are advisory
                entry.update(status="published", reasons=[], advisory=res.qa["reasons"])
                self._publish(entry, ctx, res.png, e["source_sha256"], svg=res.svg, scene=res.scene)
            else:
                entry.update(status="needs_review",
                             reasons=(["source_details_mismatch", *res.qa["source_mismatch"]]
                                      if res.qa["source_mismatch"] else res.qa["reasons"]))
            log.info("rerender %-45s %s", ctx["label"][:45], entry["status"])
            self.manifest.put(key, entry)
            results[(pi, ii)] = {"entry": entry, "ctx": ctx, "cached": False}
        return self._apply(jobs, results)

    def _write_renders(self, folder: Path, res, ctx: dict):
        """render.png / render.svg = exactly what would be published (info strip + watermark);
        plan.png / plan.svg = the bare redraw."""
        lines = strip_lines(ctx, self.fp["show_variant_in_strip"])
        (folder / "plan.png").write_bytes(res.png)
        (folder / "plan.svg").write_text(res.svg, encoding="utf-8")
        (folder / "render.png").write_bytes(compose(res.png, lines, self.cfg)[0])
        (folder / "render.svg").write_text(compose_svg(res.svg, lines, self.cfg), encoding="utf-8")
        from .cv.dxf import scene_to_dxf
        (folder / "plan.dxf").write_text(scene_to_dxf(res.scene, textures=self.cfg.cv.get("floor_texture", True)),
                                         encoding="ascii")

    def _publish(self, entry: dict, ctx: dict, image: bytes, sha: str, svg: str | None = None,
                 scene=None):
        slug = file_slug(ctx)
        final, fw, fh = compose(image, strip_lines(ctx, self.fp["show_variant_in_strip"]), self.cfg)
        sha8 = hashlib.sha256(f"{sha}|{self.pv}|{entry['model']}".encode()).hexdigest()[:8]
        name = object_name(self.cfg, self.project_id, slug, sha8)
        folder = self.out_dir / "floorplans_homish"
        (folder / "raw").mkdir(parents=True, exist_ok=True)
        local = folder / f"{slug}_{sha8}.png"
        local.write_bytes(final)
        # raw model output, no strip / watermark: lets tools/make_style_reference.py use any good result
        (folder / "raw" / f"{slug}_{sha8}.{EXT.get(image_mime(image), 'png')}").write_bytes(image)
        url = self.uploader.upload(final, name)
        entry.update({"gcs_uri": f"gs://{self.cfg.gcp['bucket']}/{name}", "homish_url": url,
                      "width": fw, "height": fh, "local_path": str(local)})
        if scene is not None:
            # the redraw as a CAD drawing (R12 DXF, AIA layers, furniture as blocks) - kept locally,
            # uploaded only with [cv] publish_dxf
            from .cv.dxf import scene_to_dxf
            dxf = scene_to_dxf(scene, textures=self.cfg.cv.get("floor_texture", True))
            (folder / "dxf").mkdir(parents=True, exist_ok=True)
            (folder / "dxf" / f"{slug}_{sha8}.dxf").write_text(dxf, encoding="ascii")
            if self.cfg.cv.get("publish_dxf", False):
                entry["dxf_url"] = self.uploader.upload(dxf.encode("ascii"), name[:-4] + ".dxf",
                                                        content_type="image/vnd.dxf")
            entry["rooms"] = scene.room_schedule()
        if svg is not None:
            # the SVG carries the same info strip + watermark as the PNG
            svg = compose_svg(svg, strip_lines(ctx, self.fp["show_variant_in_strip"]), self.cfg)
            # vector version of the plan (no strip / watermark: the website shows the details as HTML)
            (folder / "svg").mkdir(parents=True, exist_ok=True)
            (folder / "svg" / f"{slug}_{sha8}.svg").write_text(svg, encoding="utf-8")
            if self.cfg.cv.get("publish_svg", True):
                svg_name = name[:-4] + ".svg"
                entry["svg_url"] = self.uploader.upload(svg.encode("utf-8"), svg_name, content_type="image/svg+xml")
        log.info("published %s", url)

    def _write_review(self, key: str, src: bytes, mime: str, attempts: list[dict], ctx: dict, entry: dict,
                      spec: dict | None = None):
        folder = self.out_dir / "review" / key.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("attempt_*.png"):          # don't mix attempts from an earlier run
            old.unlink()
        (folder / f"original.{EXT.get(mime, 'img')}").write_bytes(src)
        summary = []
        for a in attempts:
            if a.get("image"):
                (folder / f"attempt_{a['attempt']}.png").write_bytes(a["image"])
            summary.append({"attempt": a["attempt"], "model": a.get("model"), "error": a.get("error"),
                            "text": {k: v for k, v in (a.get("text") or {}).items() if k != "raw"},
                            "vision": (a.get("vision") or {}).get("result"),
                            "reasons": (a.get("text") or {}).get("reasons", []) + (a.get("vision") or {}).get("reasons", [])
                                       + (a.get("details") or {}).get("reasons", [])})
        (folder / "qa.json").write_text(json.dumps({"plan_context": ctx, "spec": spec, "entry": entry,
                                                    "attempts": summary},
                                                   indent=2, ensure_ascii=False, default=list), encoding="utf-8")
        entry["review_dir"] = str(folder)
        log.warning("needs_review %s -> %s (%s)", ctx["label"], folder, "; ".join(entry["reasons"][:3]))

    # ------------------------------------------------------------------ write results into the record
    def _apply(self, jobs, results) -> dict[str, Any]:
        counts = {"published": 0, "needs_review": 0, "error": 0, "cached": 0}
        for pi, ii, plan, img in jobs:
            res = results.get((pi, ii)) or {}
            e, ctx = res.get("entry") or {}, res.get("ctx") or self.context(plan, img)
            plan["unit_spec"] = unit_spec(ctx)
            img["homish"] = {
                "status": e.get("status"),
                "url": e.get("homish_url") if e.get("status") == "published" else None,
                "alt": alt_text(ctx), "caption": caption(ctx),
                "width": e.get("width"), "height": e.get("height"),
                "info_strip": bool(self.fp["info_strip"]),
                "model": e.get("model"), "prompt_version": e.get("prompt_version"),
                "qa": e.get("qa"), "reasons": e.get("reasons", []),
            }
            if e.get("engine") == "cv":
                img["homish"]["svg_url"] = e.get("svg_url") if e.get("status") == "published" else None
                if e.get("dxf_url"):
                    img["homish"]["dxf_url"] = e["dxf_url"] if e.get("status") == "published" else None
                if e.get("rooms"):
                    img["homish"]["rooms"] = e["rooms"]          # room schedule: label, dimension, area
            counts[e.get("status", "error") if e.get("status") in counts else "error"] += 1
            counts["cached"] += 1 if res.get("cached") else 0
        return {"images": len(jobs), **counts}
