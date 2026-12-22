"""
One run, many projects: scrape -> enrich -> bundle, for every link, several projects at once.

  python scraper_99acres.py URL [URL ...]                  # the usual entry point (see its --help)
  python scraper_99acres.py --urls-file project_links/batches/bengaluru_tosif.csv --workers 3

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
import csv
import io
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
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
    resume: bool = False          # skip projects finished by an earlier run; continue interrupted ones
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


URL_COLUMNS = ("links", "link", "urls", "url", "project_url", "project_link", "99acres_url")


def read_url_file(path: Path) -> list[str]:
    """Every link in a .csv (a Links/URL column, else the first cell that is a link) or a text file
    (one per line, # comments). Header rows, blank rows and non-link cells are ignored."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"links file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")     # utf-8-sig: Excel's BOM must not stick to the header
    found: list[str] = []
    if path.suffix.lower() in (".csv", ".tsv"):
        rows = list(csv.reader(io.StringIO(text), delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
        col = None
        if rows:
            header = [c.strip().lower() for c in rows[0]]
            col = next((header.index(n) for n in URL_COLUMNS if n in header), None)
            if col is not None:
                rows = rows[1:]
        for row in rows:
            cells = [row[col]] if col is not None and col < len(row) else row
            link = next((c.strip() for c in cells if c.strip().lower().startswith(("http://", "https://"))), None)
            if link:
                found.append(link)
        return found
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line.lower().startswith(("http://", "https://")):
            found.append(line)
        elif line:
            log.warning("%s: ignoring %r (not a link)", path.name, line[:80])
    return found


def read_urls(urls: list[str], urls_file: Path | list[Path] | None = None) -> list[str]:
    """Links from the command line and/or link files (.csv or .txt), duplicates dropped, order kept."""
    found = list(urls)
    files = urls_file if isinstance(urls_file, (list, tuple)) else [urls_file] if urls_file else []
    for f in files:
        found.extend(read_url_file(f))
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
        self.done = self.work / "done.json"     # written after the bundle + zip: the project is complete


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
        if self.opts.resume and self.is_done(paths):
            done = json.loads(paths.done.read_text(encoding="utf-8"))
            log.info("[%s] already finished on %s - skipped (use --redo to process it again)", key,
                     done.get("finished_at"))
            result.update(done, status="ok", skipped=True)
            return result
        paths.done.unlink(missing_ok=True)
        started = time.time()
        stage = "scrape"
        try:
            # resume: a project interrupted after its scrape continues from the saved record, no browser
            if self.opts.resume and paths.scraped.exists() and not self.opts.reuse_scrape:
                log.info("[%s] continuing from the scrape saved by an interrupted run", key)
                record = json.loads(paths.scraped.read_text(encoding="utf-8"))
            else:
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
        _write_json(paths.done, {**result, "finished_at": now_iso()})   # written last: marks a complete project
        return result

    def is_done(self, paths: ProjectPaths) -> bool:
        """Finished by an earlier run: done marker, bundle manifest, and the zip when zips are on."""
        return (paths.done.exists() and (paths.bundle / "manifest.json").exists()
                and (paths.zip.exists() or not self.opts.zip))

    def run(self, urls: list[str]) -> list[dict]:
        """Every project is saved (bundle, zip, done marker) the moment it finishes, and the run report is
        rewritten after each one, so a crash or Ctrl+C loses at most the projects still in progress."""
        workers = max(1, min(self.opts.workers, len(urls) or 1))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")[:-3]
        self._report_path = Path(self.opts.out) / "runs" / f"run-{stamp}.json"
        results: list[dict | None] = [None] * len(urls)
        lock = threading.Lock()

        def save(state: str):
            done = [r for r in results if r]
            pending = [{"url": u, "key": project_key(u), "status": "pending"}
                       for u, r in zip(urls, results) if r is None]
            _write_json(self._report_path, {"state": state, "started_at": started_at, "updated_at": now_iso(),
                                            "finished": len(done), "total": len(urls),
                                            "projects": done + pending})

        def one(i: int, url: str):
            r = self.process(url)
            with lock:
                results[i] = r
                save("running")
                n = sum(x is not None for x in results)
            log.info("progress %d/%d (%s %s)", n, len(urls), r["status"].upper(), r.get("key") or url)

        started_at = now_iso()
        save("running")
        log.info("%d project(s), %d in parallel -> %s (report: %s)", len(urls), workers, self.opts.out,
                 self._report_path)
        try:
            if workers == 1:
                for i, u in enumerate(urls):
                    one(i, u)
            else:
                pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="project")
                try:
                    pending = {pool.submit(one, i, u) for i, u in enumerate(urls)}
                    while pending:   # short waits: Ctrl+C is not delivered during a long blocking wait on Windows
                        finished, pending = wait(pending, timeout=1.0)
                        for f in finished:
                            f.result()
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
        except KeyboardInterrupt:
            with lock:
                save("interrupted")
            log.warning("interrupted: %d/%d project(s) finished and saved; no new project starts. "
                        "Run the same command again to continue with the rest (report: %s)", sum(r is not None for r in results), len(urls),
                        self._report_path)
            raise
        with lock:
            save("finished")
        final = [r for r in results if r]
        self.report(final)
        return final

    def report(self, results: list[dict]) -> Path:
        path = getattr(self, "_report_path", None)
        if path is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")[:-3]
            path = Path(self.opts.out) / "runs" / f"run-{stamp}.json"
            _write_json(path, {"state": "finished", "finished_at": now_iso(), "projects": results})
        ok = sum(r["status"] == "ok" for r in results)
        skipped = sum(bool(r.get("skipped")) for r in results)
        print(f"\n{ok}/{len(results)} project(s) bundled"
              + (f", {skipped} of them finished in an earlier run" if skipped else "") + f"  (report: {path})")
        if self.opts.zip and ok:
            print(f"  all zips: {Path(self.opts.out) / FINAL_DIR}")
        for r in results:
            where = r.get("zip") or r.get("bundle") or ""
            print(f"  [{'OK' if r['status'] == 'ok' else 'FAILED':<6}] {r.get('key') or r['url']}  "
                  f"{where if r['status'] == 'ok' else r.get('error', '')}")
        return path
