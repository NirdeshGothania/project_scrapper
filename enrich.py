"""
Re-run enrichment and rebuild the upload bundle for projects that were already scraped
(no browser, no 99acres page load). The normal entry point is scraper_99acres.py, which does
scrape + enrich + bundle in one go; use this after changing the floor-plan engine or settings.

  python enrich.py output/<key>                      # redraw floor plans, description, rebuild bundle + zip
  python enrich.py "output/*"                        # every project in output/
  python enrich.py --csv project_links/batches/bengaluru_tosif.csv   # the projects of a links CSV
  python enrich.py output/<key> --no-description     # no Google Cloud call
  python enrich.py output/<key> --force              # ignore the caches (redraw, rewrite)
  python enrich.py output/<key> --dry-run            # what would run
  python enrich.py output/<old-slug>/project.json    # an older layout: migrated to output/<key>/
  python enrich.py --check                           # verify the Vertex AI setup (description model)

Google Cloud is used only for the description (Vertex AI text model). See pipeline.py for the layout.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import shutil
import sys
from pathlib import Path

from homish_enrich.config import load_config
from homish_enrich.description import DescriptionStage
from homish_enrich.floorplans import FloorPlanStage
from homish_enrich.manifest import Manifest
from pipeline import Options, Pipeline, ProjectPaths, project_key, read_urls

log = logging.getLogger("enrich")


def locate(arg: str) -> list[tuple[ProjectPaths, Path]]:
    """(paths, scraped record file) for a project folder, a glob, or an older-layout project.json."""
    out: list[tuple[ProjectPaths, Path]] = []
    matches = glob.glob(arg) if any(ch in arg for ch in "*?[") else [arg]
    for m in matches:
        p = Path(m)
        if p.is_dir() and (p / "work" / "project.scraped.json").exists():
            out.append((ProjectPaths(p.parent, p.name), p / "work" / "project.scraped.json"))
            continue
        legacy = p if p.is_file() else p / "project.json"
        if legacy.is_file():
            record = json.loads(legacy.read_text(encoding="utf-8"))
            key = project_key((record.get("meta") or {}).get("url") or "")
            if not key:
                log.error("no 99acres link in %s (meta.url) - cannot name the project folder", legacy)
                continue
            paths = ProjectPaths(legacy.parent.parent, key)
            paths.work.mkdir(parents=True, exist_ok=True)
            if not paths.scraped.exists():
                shutil.copyfile(legacy, paths.scraped)
                old_src = legacy.parent / "raw" / "floorplan_src"
                if old_src.is_dir() and not (paths.work / "raw" / "floorplan_src").exists():
                    shutil.copytree(old_src, paths.work / "raw" / "floorplan_src")
                log.info("migrated %s -> %s", legacy, paths.root)
            out.append((paths, paths.scraped))
        elif p.is_dir() and p.name not in ("runs", "final_output"):
            log.debug("skip %s (not a scraped project)", p)
        elif not p.exists():
            log.error("not found: %s", m)
    return out


def run_check(cfg) -> int:
    ok = True

    def step(name, fn):
        nonlocal ok
        try:
            detail = fn()
            print(f"  [OK]   {name}" + (f" - {detail}" if detail else ""))
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {name}: {type(e).__name__}: {str(e)[:300]}")

    print(f"Vertex AI project {cfg.gcp['project_id']}, location {cfg.gcp['location']} (description rewrite only)")

    def creds():
        from homish_enrich.gcp import load_credentials
        return load_credentials(cfg)[1]
    step("Google Cloud credentials", creds)

    def text_model():
        from homish_enrich.gcp import VertexClient
        return f"{cfg.models['text_model']} replied {VertexClient(cfg).ping()!r}"
    step("Vertex AI API + text model", text_model)
    print("\nAll checks passed." if ok else "\nSome checks failed - the pipeline still runs with --no-description.")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Re-run floor plans + description and rebuild Homish upload bundles")
    ap.add_argument("paths", nargs="*", help="output/<key> folders, globs, or an older-layout project.json")
    ap.add_argument("--urls-file", "--csv", dest="urls_file", type=Path, action="append", default=[],
                    help="CSV (Links column) or text file of 99acres links: re-run the projects of those links "
                         "that were already scraped into --out; repeatable")
    ap.add_argument("--out", type=Path, default=Path("output"), help="output folder for --csv (default: ./output)")
    ap.add_argument("--config", help="path to enrich.config.toml")
    ap.add_argument("--dry-run", action="store_true", help="show what would run; nothing is written")
    ap.add_argument("--force", action="store_true", help="ignore the caches")
    ap.add_argument("--retry-checks", action="store_true", help="redraw floor plans flagged needs_check")
    ap.add_argument("--no-description", action="store_true", help="skip the Vertex AI description rewrite")
    ap.add_argument("--no-zip", action="store_true", help="only rebuild the bundle folder")
    ap.add_argument("--debug", action="store_true", help="write floor-plan stage overlays to work/debug/")
    ap.add_argument("--workers", type=int, help="projects in parallel (default: [pipeline] workers)")
    ap.add_argument("--check", action="store_true", help="verify the Vertex AI setup and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "urllib3", "google", "google_genai", "google.auth"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    if args.check:
        return run_check(cfg)
    found = [x for a in args.paths for x in locate(a)]
    if args.urls_file:
        try:
            links = read_urls([], args.urls_file)
        except FileNotFoundError as e:
            ap.error(str(e))
        missing = 0
        for url in links:
            key = project_key(url)
            if not key:
                log.warning("SKIP %s: not a 99acres project link", url)
                continue
            if (args.out / key / "work" / "project.scraped.json").exists():
                found.extend(locate(str(args.out / key)))
            else:
                missing += 1
                log.warning("not scraped yet, run scraper_99acres.py first: %s", key)
        log.info("%d link(s) in %s: %d scraped, %d not scraped yet", len(links),
                 ", ".join(map(str, args.urls_file)), len(links) - missing, missing)
    seen: set[Path] = set()
    found = [x for x in found if not (x[0].root.resolve() in seen or seen.add(x[0].root.resolve()))]
    if not found:
        ap.error("give at least one scraped project folder, --csv FILE (or use --check)")

    if args.dry_run:
        for paths, scraped in found:
            record = json.loads(scraped.read_text(encoding="utf-8"))
            man = Manifest(paths.work / "enrich_manifest.json")
            from homish_enrich.bundle import BundleWriter
            plan = FloorPlanStage(cfg, record, paths.work, man, writer=BundleWriter(paths.bundle), force=args.force,
                                  retry_checks=args.retry_checks).plan_dry_run()
            print(f"\n== {record.get('hero', {}).get('project_name') or paths.key}  ({paths.root})")
            print(f"  floor plans : {plan['images']} images, {plan['to_generate']} to redraw, {plan['cached']} cached "
                  f"({plan['engine']}, no API calls)")
            for j in plan["jobs"]:
                warn = f"  WARN {'; '.join(j['warnings'])}" if j["warnings"] else ""
                print(f"     [{j['status']:<12}] {j['label']:<40} {j['area'] or ''}{warn}")
            if not args.no_description:
                st = DescriptionStage(cfg, record, man, force=args.force)
                print(f"  description : {'cached' if st.is_cached() else '1 Vertex text call'}")
        return 0

    pcfg = cfg.get("pipeline", {})
    opts = Options(out=found[0][0].root.parent, workers=args.workers or int(pcfg.get("workers", 2)),
                   download_workers=int(pcfg.get("download_workers", 4)),
                   zip=bool(pcfg.get("zip", True)) and not args.no_zip, description=not args.no_description,
                   reuse_scrape=True, force=args.force, retry_checks=args.retry_checks, debug=args.debug)
    pipe = Pipeline(cfg, opts, scraper_factory=lambda: (_ for _ in ()).throw(RuntimeError("enrich.py never scrapes")))
    urls = []
    for paths, scraped in found:
        url = (json.loads(scraped.read_text(encoding="utf-8")).get("meta") or {}).get("url") or ""
        if project_key(url) != paths.key:
            log.error("%s: meta.url %r does not match the folder name", paths.root, url)
            continue
        if paths.root.parent != opts.out:
            log.error("%s: all projects must be in one output folder (%s)", paths.root, opts.out)
            continue
        urls.append(url)
    results = pipe.run(urls)
    return 0 if results and all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
