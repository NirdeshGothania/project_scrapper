"""
Floor-plan stage: redraw every floor_plans.plans[*].images_2d[*] with the OpenCV engine
(PLAN_cv_floorplan_redraw.md - no generative AI, no API calls, no cloud upload).

  download (cached in work/raw/floorplan_src/) -> homish_enrich.cv.redraw: colour layers -> walls /
  windows / doors / rooms -> OCR text -> vector scene -> PNG -> deterministic QA
  -> info strip + watermark (Pillow) -> written into the upload bundle (images/floorplans/)

Every image ends with one status:
  published    the redraw passed every QA check
  needs_check  the redraw has walls and rooms but failed a QA check (or the drawing disagrees with the
               listing). It is still put in the bundle, flagged, so the admin can preview it on Homish
               and keep, replace or remove it there. Nothing is sent to a review folder.
  unusable     the engine found no walls / rooms: nothing is put in the bundle
  error        the source could not be downloaded or the engine crashed (retried on the next run)

The 99acres original is never put in the bundle.
"""

from __future__ import annotations

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .config import Config
from .manifest import Manifest, floorplan_key, now_iso
from .media import EXT, download, image_mime
from .plan_context import alt_text, build_plan_context, caption, file_slug, strip_lines, unit_spec
from .qa import brand_words
from .watermark import compose

log = logging.getLogger("homish_enrich.floorplans")

STATUSES = ("published", "needs_check", "unusable", "error")
BUNDLE_DIR = "images/floorplans"


def iter_images(record: dict):
    """Yield (plan_index, image_index, plan, image) for every 2D plan image."""
    for pi, plan in enumerate(record.get("floor_plans", {}).get("plans", [])):
        for ii, img in enumerate(plan.get("images_2d") or []):
            if img.get("url"):
                yield pi, ii, plan, img


def usable(res) -> bool:
    """A redraw is worth showing to a person when the engine found walls and at least one room."""
    return bool(res.png) and bool(res.scene.rooms) and bool((res.qa.get("metrics") or {}).get("wall_rects"))


class FloorPlanStage:
    def __init__(self, cfg: Config, record: dict, work_dir: Path, manifest: Manifest, writer=None,
                 force: bool = False, retry_checks: bool = False):
        from .cv import ENGINE_VERSION

        self.cfg, self.record, self.work_dir, self.manifest = cfg, record, work_dir, manifest
        self.writer, self.force, self.retry_checks = writer, force, retry_checks
        self.fp = cfg.floorplans
        self.pv = self.fp["prompt_version"]
        self.model = ENGINE_VERSION
        self.brands = brand_words(record.get("hero", {}).get("builder"))

    def context(self, plan, img) -> dict:
        return build_plan_context(plan, img, self.record, include_status=self.fp["include_status_in_strip"])

    # ------------------------------------------------------------------ cache rules
    def _accept(self, e: dict | None) -> bool:
        """Reuse a manifest entry made by this engine + style version whose bundle file still exists."""
        if not e or self.force or e.get("prompt_version") != self.pv or e.get("model") != self.model:
            return False
        if e.get("status") == "published" or (e.get("status") == "needs_check" and not self.retry_checks):
            return bool(self.writer and self.writer.exists(e.get("bundle_ref")))
        return e.get("status") == "unusable" and not self.retry_checks

    # ------------------------------------------------------------------ dry run
    def plan_dry_run(self) -> dict[str, Any]:
        jobs = []
        for _, _, plan, img in iter_images(self.record):
            ctx = self.context(plan, img)
            found = self.manifest.by_source_url(img["url"])
            e = found[0] if found else None
            status = "forced" if self.force else (e["status"] if e and self._accept(e) else "new")
            jobs.append({"plan_id": plan.get("id"), "label": ctx["label"], "area": ctx.get("area_label"),
                         "status": status, "warnings": ctx["warnings"]})
        todo = [j for j in jobs if j["status"] in ("new", "forced")]
        return {"images": len(jobs), "to_generate": len(todo), "cached": len(jobs) - len(todo),
                "engine": self.model, "jobs": jobs}

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        if self.writer is None:
            raise RuntimeError("bundle writer not configured")
        jobs = list(iter_images(self.record))
        results: dict[tuple[int, int], dict] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.fp["concurrency"])) as pool:
            futs = {pool.submit(self._process, plan, img): (pi, ii) for pi, ii, plan, img in jobs}
            for fut in as_completed(futs):
                pi, ii = futs[fut]
                try:
                    results[(pi, ii)] = fut.result()
                except Exception as e:  # noqa: BLE001 - one image must not stop the project
                    log.error("floor plan %s/%s failed: %s: %s", pi, ii, type(e).__name__, str(e)[:300])
                    log.debug("traceback", exc_info=True)
                    results[(pi, ii)] = {"entry": {"status": "error", "reasons": [f"{type(e).__name__}: {str(e)[:300]}"]},
                                         "ctx": None, "cached": False}
        return self._apply(jobs, results)

    def _source(self, url: str) -> bytes:
        """Download the original once; later runs read it from work/raw/floorplan_src/."""
        if not self.fp.get("cache_sources", True):
            return download(url)
        folder = self.work_dir / "raw" / "floorplan_src"
        stem = hashlib.sha1(url.encode()).hexdigest()[:16]
        hit = next(iter(folder.glob(f"{stem}.*")), None) if folder.exists() else None
        if hit:
            return hit.read_bytes()
        data = download(url)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stem}.{EXT.get(image_mime(data), 'img')}").write_bytes(data)
        return data

    def _process(self, plan: dict, img: dict) -> dict:
        from .cv import redraw

        ctx = self.context(plan, img)
        src = self._source(img["url"])
        sha = hashlib.sha256(src).hexdigest()
        key = floorplan_key(plan.get("id") or "plan", sha)
        cached = self.manifest.get(key)
        if self._accept(cached):
            log.info("cached  %-45s %s", ctx["label"][:45], cached["status"])
            return {"entry": cached, "ctx": ctx, "cached": True}

        res = redraw(src, ctx, self.cfg, builder=self.record.get("hero", {}).get("builder"),
                     brands=self.brands, debug=bool(self.cfg.cv.get("debug")))
        q = res.qa
        entry: dict[str, Any] = {
            "plan_id": plan.get("id"), "source_url": img["url"], "source_sha256": sha,
            "prompt_version": self.pv, "model": self.model, "profile": res.profile, "mode": res.scene.mode,
            "seconds": res.seconds, "created_at": now_iso(), "qa": self._qa(q),
        }
        if q["pass"] and not q["source_mismatch"]:
            entry.update(status="published", reasons=[])
        elif usable(res):
            reasons = (["source_details_mismatch", *q["source_mismatch"]] if q["source_mismatch"] else list(q["reasons"]))
            entry.update(status="needs_check", reasons=reasons)
        else:
            entry.update(status="unusable", reasons=list(q["reasons"]) or ["no walls or rooms found"])
        log.info("cv      %-45s %s %s %.1fs", ctx["label"][:45], entry["status"], res.scene.mode, res.seconds)
        if entry["status"] in ("published", "needs_check"):
            self._publish(entry, ctx, res, sha)
        if self.cfg.cv.get("debug"):
            self._write_debug(key, src, res, ctx, entry)
        self.manifest.put(key, entry)
        return {"entry": entry, "ctx": ctx, "cached": False}

    @staticmethod
    def _qa(q: dict) -> dict:
        m = q["metrics"]
        return {"text": "pass" if not m.get("text_low_conf") and not m.get("dims_geometry_mismatch") else "fail",
                "plan_details": "fail" if q["source_mismatch"] else "pass",
                "bedrooms": q["bedrooms"], "toilets": q["toilets"], "extras_found": q["extras_found"],
                "round_trip": m.get("round_trip"), "wall_iou": m.get("wall_iou")}

    def _publish(self, entry: dict, ctx: dict, res, sha: str):
        """Info strip + watermark, then into the bundle. Local copies (bare PNG, DXF) stay in work/."""
        from .cv.dxf import scene_to_dxf

        slug = file_slug(ctx)
        final, fw, fh = compose(res.png, strip_lines(ctx, self.fp["show_variant_in_strip"]), self.cfg)
        sha8 = hashlib.sha256(f"{sha}|{self.pv}|{self.model}".encode()).hexdigest()[:8]
        name = f"{slug}_{sha8}"
        ref = self.writer.write(final, f"{BUNDLE_DIR}/{name}.png", "image/png")
        work = self.work_dir / "floorplans"
        (work / "raw").mkdir(parents=True, exist_ok=True)
        (work / "raw" / f"{name}.png").write_bytes(res.png)                       # bare redraw, no strip / mark
        (work / "dxf").mkdir(parents=True, exist_ok=True)
        (work / "dxf" / f"{name}.dxf").write_text(scene_to_dxf(res.scene, textures=self.cfg.cv.get("floor_texture", True)),
                                                  encoding="ascii")
        entry.update({"bundle_ref": ref, "width": fw, "height": fh, "rooms": res.scene.room_schedule()})
        log.info("bundled %s (%s)", ref, entry["status"])

    def _write_debug(self, key: str, src: bytes, res, ctx: dict, entry: dict):
        """--debug only: stage overlays + the editable scene in work/debug/<key>/ (never in the bundle)."""
        from .cv import debug as dbg

        folder = self.work_dir / "debug" / key.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"original.{EXT.get(image_mime(src), 'img')}").write_bytes(src)
        if res.png:
            (folder / "plan.png").write_bytes(res.png)
        (folder / "scene.json").write_text(res.scene.to_json(), encoding="utf-8")
        if res.debug:
            dbg.write(folder / "overlays", res.debug)
        (folder / "qa.json").write_text(json.dumps(
            {"plan_context": ctx, "entry": entry, "qa": {k: v for k, v in res.qa.items() if k != "spec"}},
            indent=2, ensure_ascii=False, default=list), encoding="utf-8")

    # ------------------------------------------------------------------ write results into the record
    def _apply(self, jobs, results) -> dict[str, Any]:
        counts = {s: 0 for s in STATUSES} | {"cached": 0}
        for pi, ii, plan, img in jobs:
            res = results.get((pi, ii)) or {}
            e, ctx = res.get("entry") or {}, res.get("ctx") or self.context(plan, img)
            status = e.get("status") if e.get("status") in STATUSES else "error"
            plan["unit_spec"] = unit_spec(ctx)
            img["homish"] = {
                "status": status,
                "ref": e.get("bundle_ref") if status in ("published", "needs_check") else None,
                "alt": alt_text(ctx), "caption": caption(ctx),
                "width": e.get("width"), "height": e.get("height"),
                "engine": e.get("model"), "prompt_version": e.get("prompt_version"),
                "qa": e.get("qa"), "reasons": e.get("reasons", []),
            }
            if e.get("rooms"):
                img["homish"]["rooms"] = e["rooms"]           # room schedule: label, dimension, area
            counts[status] += 1
            counts["cached"] += 1 if res.get("cached") else 0
        return {"images": len(jobs), **counts}
