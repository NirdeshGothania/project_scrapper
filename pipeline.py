"""
One run, many projects: scrape -> enrich -> bundle, for every link, several projects at once.

  python scraper_99acres.py URL [URL ...]                  # the usual entry point (see its --help)
  python scraper_99acres.py --urls-file links.txt --workers 3

Per project (output/<key>/, key = the project part of the link, e.g. prestige-shantiniketan-whitefield-bangalore-east-r4172):

  bundle/            upload THIS folder on Homish (Manage Apartment Projects -> Import), or the zip:
    manifest.json    format, counts, file list
    project.json     the project; every file is referenced as "bundle:<path>", no portal links
    images/gallery/exterior/  images/gallery/amenity/  images/floorplans/  images/logos/
    documents/brochure-....pdf
  work/             caches the next run reuses: raw API payloads, registry pages (OCR input),
                     floor-plan originals, enrich_manifest.json, project.scraped.json,
                     project.enriched.json, debug overlays (--debug)

output/final_output/<key>.zip   the bundle as one file - the zips of ALL projects collected in one folder

output/runs/run-<time>.json lists every project of the run with its status and counts.

Stages:
  1 scrape       Selenium + same-origin JSON endpoints (scraper_99acres.NinetyNineAcresScraper)
  2 floor plans  OpenCV redraw + Homish strip + watermark, straight into bundle/images/floorplans/
  3 description  Vertex AI text model (the only Google Cloud call); skipped cleanly when unavailable
  4 bundle       gallery (exterior + amenity), logos and brochure downloaded; project.json + manifest; zip
"""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from homish_enrich.bundle import BundleBuilder, BundleWriter, project_slug, write_zip
from homish_enrich.config import Config
from homish_enrich.description import DescriptionStage
from homish_enrich.floorplans import FloorPlanStage
from homish_enrich.manifest import Manifest, now_iso
from homish_enrich.media import download

log = logging.getLogger("pipeline")

URL_RE = re.compile(r"^https?://(?:www\.)?99acres\.com/([a-z0-9-]+?)-npxid-([a-z0-9]+)(?:[/?#].*)?$", re.I)


@dataclass
class Options:
    out: Path = Path("output")
    workers: int = 2
    download_workers: int = 4
    zip: bool = True
    description: bool = True
    reuse_scrape: bool = False
    force: bool = False
    retry_checks: bool = False
    debug: bool = False
    show_browser: bool = False
    chrome_profile: str | None = None
    max_listing_pages: int = 20
    registry_pages: int = 10
    delay: float = 1.0
    timeout: int = 30


def project_key(url: str) -> str | None:
    """'…/prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172' -> 'prestige-shantiniketan-whitefield-bangalore-east-r4172'."""
    m = URL_RE.match((url or "").strip())
    return f"{m.group(1).lower()}-{m.group(2).lower()}"[:120] if m else None


def read_urls(urls: list[str], urls_file: Path | None = None) -> list[str]:
    """Links from the command line and/or a file (one per line, # comments), duplicates dropped, order kept."""
    found = list(urls)
    if urls_file:
        for line in Path(urls_file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                found.append(line)
    out, seen = [], set()
    for u in found:
        key = project_key(u) or u
        if key not in seen:
            seen.add(key)
            out.append(u.strip())
    return out


FINAL_DIR = "final_output"   # every project's zip lands here: <out>/final_output/<key>.zip


class ProjectPaths:
    def __init__(self, out: Path, key: str):
        self.key = key
        self.root = Path(out) / key
        self.bundle = self.root / "bundle"
        self.work = self.root / "work"
        self.final = Path(out) / FINAL_DIR
        self.zip = self.final / f"{key}.zip"
        self.legacy_zip = self.root / f"{key}.zip"   # where older runs wrote it
        self.scraped = self.work / "project.scraped.json"
        self.enriched = self.work / "project.enriched.json"


def _write_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class Pipeline:
    def __init__(self, cfg: Config, opts: Options, scraper_factory: Callable[[], Any] | None = None,
                 fetch: Callable[..., bytes] = download, vertex: Any = None):
        self.cfg, self.opts, self.fetch = cfg, opts, fetch
        self.scraper_factory = scraper_factory or self._default_scraper
        if opts.debug:
            cfg.cv["debug"] = True
        self.vertex = vertex
        self.description = opts.description and cfg.description.get("enabled", True)
        # Chrome locks a user-data-dir: with a shared profile only one browser can run at a time
        self._scrape_slots = threading.Semaphore(1 if opts.chrome_profile else max(1, opts.workers))

    def _default_scraper(self):
        from scraper_99acres import NinetyNineAcresScraper

        o = self.opts
        return NinetyNineAcresScraper(headless=not o.show_browser, timeout=o.timeout, chrome_profile=o.chrome_profile,
                                      max_listing_pages=o.max_listing_pages, delay=o.delay,
                                      registry_pages=o.registry_pages)

    def _vertex_client(self):
        """One Vertex client per run (shared rate limiter). No credentials -> descriptions are skipped."""
        if not self.description or self.vertex is not None:
            return self.vertex
        try:
            from homish_enrich.gcp import VertexClient
            self.vertex = VertexClient(self.cfg)
        except Exception as e:  # noqa: BLE001
            log.warning("Vertex AI is not available (%s: %s) - descriptions are kept as scraped and Homish "
                        "will ask for a rewrite", type(e).__name__, str(e)[:200])
            self.description = False
        return self.vertex

    # ------------------------------------------------------------------ stages
    def scrape(self, url: str, paths: ProjectPaths) -> dict:
        if self.opts.reuse_scrape and paths.scraped.exists():
            log.info("[%s] reusing %s", paths.key, paths.scraped)
            return json.loads(paths.scraped.read_text(encoding="utf-8"))
        with self._scrape_slots:
            with self.scraper_factory() as scraper:
                record = scraper.scrape(url, paths.work, save_raw=True)
        _write_json(paths.scraped, record)
        return record

    def enrich(self, record: dict, paths: ProjectPaths) -> tuple[dict, dict]:
        rec = copy.deepcopy(record)
        manifest = Manifest(paths.work / "enrich_manifest.json")
        writer = BundleWriter(paths.bundle)
        summary: dict[str, Any] = {"run_at": now_iso()}
        started = time.time()
        summary["floorplans"] = FloorPlanStage(self.cfg, rec, paths.work, manifest, writer=writer,
                                               force=self.opts.force, retry_checks=self.opts.retry_checks).run()
        vertex = self._vertex_client()
        if self.description and vertex is not None:
            try:
                summary["description"] = DescriptionStage(self.cfg, rec, manifest, vertex=vertex,
                                                          force=self.opts.force).run()
            except Exception as e:  # noqa: BLE001 - the scraped text stays; Homish asks for a rewrite
                log.warning("[%s] description failed: %s: %s", paths.key, type(e).__name__, str(e)[:200])
                summary["description"] = {"status": "error", "problems": [f"{type(e).__name__}: {e}"]}
        else:
            summary["description"] = {"status": "skipped"}
        summary["seconds"] = round(time.time() - started, 1)
        rec.setdefault("meta", {})["enrichment"] = summary
        _write_json(paths.enriched, rec)
        return rec, summary

    def bundle(self, rec: dict, paths: ProjectPaths) -> dict:
        builder = BundleBuilder(rec, BundleWriter(paths.bundle), project_slug(rec, paths.key), fetch=self.fetch,
                                workers=self.opts.download_workers)
        manifest = builder.build()
        if self.opts.zip:
            write_zip(paths.bundle, paths.zip)
        elif paths.zip.exists():
            paths.zip.unlink()
        if paths.legacy_zip.exists():   # a stale copy from the old layout must not be uploaded by mistake
            paths.legacy_zip.unlink()
        return manifest

    # ------------------------------------------------------------------ one project / many
    def process(self, url: str) -> dict:
        key = project_key(url)
        result: dict[str, Any] = {"url": url, "key": key, "status": "failed"}
        if not key:
            result["error"] = "not a 99acres project link (…-npxid-…)"
            log.error("SKIP %s: %s", url, result["error"])
            return result
        paths = ProjectPaths(self.opts.out, key)
        started = time.time()
        stage = "scrape"
        try:
            record = self.scrape(url, paths)
            stage = "enrich"
            rec, summary = self.enrich(record, paths)
            stage = "bundle"
            manifest = self.bundle(rec, paths)
        except Exception as e:  # noqa: BLE001 - one project must not stop the run
            result.update(error=f"{stage}: {type(e).__name__}: {str(e)[:300]}", seconds=round(time.time() - started, 1))
            log.error("FAILED %s at %s: %s", key, stage, e)
            log.debug("traceback", exc_info=True)
            return result
        fp = manifest["counts"]["floorplans"]
        result.update(status="ok", project=manifest.get("project_name"), bundle=str(paths.bundle),
                      zip=str(paths.zip) if self.opts.zip else None, counts=manifest["counts"],
                      description=summary["description"].get("status"), problems=manifest["problems"],
                      seconds=round(time.time() - started, 1))
        log.info("[%s] bundle ready: %d exterior + %d amenity photos, %d/%d floor plans (%d need a check), "
                 "brochure %s, description %s -> %s", key, manifest["counts"]["gallery_exterior"],
                 manifest["counts"]["gallery_amenity"], fp["published"] + fp["needs_check"], fp["total"],
                 fp["needs_check"], "yes" if manifest["counts"]["brochure"] else "no", result["description"],
                 paths.zip if self.opts.zip else paths.bundle)
        return result

    def run(self, urls: list[str]) -> list[dict]:
        workers = max(1, min(self.opts.workers, len(urls) or 1))
        log.info("%d project(s), %d in parallel -> %s", len(urls), workers, self.opts.out)
        if workers == 1:
            results = [self.process(u) for u in urls]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="project") as pool:
                results = list(pool.map(self.process, urls))
        self.report(results)
        return results

    def report(self, results: list[dict]) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")[:-3]
        path = Path(self.opts.out) / "runs" / f"run-{stamp}.json"
        _write_json(path, {"finished_at": now_iso(), "projects": results})
        ok = sum(r["status"] == "ok" for r in results)
        print(f"\n{ok}/{len(results)} project(s) bundled  (report: {path})")
        if self.opts.zip and ok:
            print(f"  all zips: {Path(self.opts.out) / FINAL_DIR}")
        for r in results:
            where = r.get("zip") or r.get("bundle") or ""
            print(f"  [{'OK' if r['status'] == 'ok' else 'FAILED':<6}] {r.get('key') or r['url']}  "
                  f"{where if r['status'] == 'ok' else r.get('error', '')}")
        return path
