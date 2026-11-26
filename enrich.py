"""
Homish enrichment: redraw 2D floor plans (OpenCV engine, or Vertex AI) + watermark + public GCS links,
and rewrite overview.description with Gemini 3.8 Flash.

  python enrich.py output/<slug>/project.json --only floorplans --local     # OpenCV redraw, no GCP needed
  python enrich.py output/<slug>/project.json --only floorplans --debug     # + stage overlays per plan
  python enrich.py output/<slug>/project.json --rerender            # publish scene.json files a person fixed
  python enrich.py output/<slug>/project.json --engine vertex       # use the Gemini image models instead
  python enrich.py --check                                          # verify GCP setup (do this first)
  python enrich.py output/<slug>/project.json --dry-run             # what would run, no API spend
  python enrich.py output/<slug>/project.json                       # both stages
  python enrich.py output/<slug>/project.json --only floorplans
  python enrich.py output/<slug>/project.json --only description
  python enrich.py "output/*/project.json"                          # many projects
  python enrich.py output/<slug>/project.json --local               # keep images on disk, no GCS upload
  python enrich.py output/<slug>/project.json --force               # ignore the manifest cache
  python enrich.py output/<slug>/project.json --retry-review        # regenerate needs_review images

Reads project.json (never modified) and writes project.homish.json + enrich_manifest.json next to it.
See PLAN_cv_floorplan_redraw.md (OpenCV engine) and PLAN_vertex_enrichment.md (GCP setup, Vertex engine).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import logging
import sys
import time
from pathlib import Path

from homish_enrich.config import load_config
from homish_enrich.description import DescriptionStage
from homish_enrich.floorplans import FloorPlanStage
from homish_enrich.manifest import Manifest, now_iso

log = logging.getLogger("enrich")


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        matches = glob.glob(p) if any(ch in p for ch in "*?[") else [p]
        for m in matches:
            path = Path(m)
            if path.is_dir():
                path = path / "project.json"
            if path.exists():
                out.append(path)
            else:
                log.error("not found: %s", m)
    return out


# ---------------------------------------------------------------------------------------- --check
def run_check(cfg, image_test: bool) -> int:
    ok = True

    def step(name, fn):
        nonlocal ok
        try:
            detail = fn()
            print(f"  [OK]   {name}" + (f" - {detail}" if detail else ""))
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {name}: {type(e).__name__}: {str(e)[:300]}")

    print(f"Project {cfg.gcp['project_id']}, location {cfg.gcp['location']}, bucket {cfg.gcp['bucket']}")

    def creds():
        import google.auth
        c, project = google.auth.default()
        account = getattr(c, "service_account_email", None) or getattr(c, "_account", None) or "user credentials"
        if project and project != cfg.gcp["project_id"]:
            return (f"credentials found ({account}), but their default project is '{project}'. "
                    f"Run: gcloud auth application-default login (as contact@homish.in) and "
                    f"gcloud auth application-default set-quota-project {cfg.gcp['project_id']}")
        return f"credentials found ({account}, project {project})"
    step("Application Default Credentials (§2.1 step 3)", creds)

    vertex = {}

    def text_model():
        from homish_enrich.gcp import VertexClient
        vertex["c"] = VertexClient(cfg)
        return f"{cfg.models['text_model']} replied {vertex['c'].ping()!r}"
    step("Vertex AI API + text model (§2.3, §2.4)", text_model)

    if image_test:
        import io
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        d = ImageDraw.Draw(img)
        d.rectangle([40, 40, 360, 260], outline="black", width=6)
        d.line([200, 40, 200, 260], fill="black", width=6)
        d.text((90, 140), "BED RM", fill="black")
        d.text((250, 140), "KITCHEN", fill="black")
        buf = io.BytesIO(); img.save(buf, "PNG")

        for model in cfg.models["image_models"]:
            def image_model(model=model):
                from homish_enrich.gcp import AccessError, access_hint
                if "c" not in vertex:
                    raise RuntimeError("Vertex client not created (see the text model check)")
                try:
                    out = vertex["c"]._edit_with(model, buf.getvalue(), "image/png",
                                                 "Redraw this simple 2-room floor plan cleanly. Keep both labels.",
                                                 "4:3", None)
                except AccessError as e:
                    raise RuntimeError(f"HTTP {e.code} - {access_hint(str(e), e.code)}") from e
                return f"returned {len(out):,} bytes"
            step(f"Image model {model} (§2.4)", image_model)
        print("         (the run uses the first model that passes; failing ones are skipped automatically)")
    else:
        print("  [skip] image models - run with --check-image to test them (one paid image call each)")

    def bucket():
        import requests
        from homish_enrich.storage import GCSUploader
        up = GCSUploader(cfg)
        name = f"_healthcheck/check_{int(time.time())}.txt"
        url = up.upload(b"homish ok", name, content_type="text/plain")
        r = requests.get(url, timeout=20)
        up.delete(name)
        if r.status_code != 200:
            raise RuntimeError(f"uploaded, but public URL returned HTTP {r.status_code} - "
                               "the bucket is not public (§2.5 step 10 / org policy step)")
        return f"write + public read OK ({cfg.gcp['public_base_url']})"
    step("Cloud Storage bucket write + public read (§2.5)", bucket)

    print("\nAll checks passed." if ok else "\nSome checks failed - see PLAN_vertex_enrichment.md §2.")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------- per project
def enrich_project(path: Path, cfg, args, clients: dict) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    out_dir = path.parent
    manifest = Manifest(out_dir / "enrich_manifest.json")
    homish = copy.deepcopy(record)
    name = record.get("hero", {}).get("project_name") or path.parent.name
    started = time.time()
    summary: dict = {"run_at": now_iso(), "models": dict(cfg.models)}

    do_fp = args.only in (None, "floorplans")
    do_desc = args.only in (None, "description")

    if args.dry_run:
        print(f"\n== {name}  ({path})")
        if do_fp:
            plan = FloorPlanStage(cfg, homish, out_dir, manifest, force=args.force,
                                  retry_review=args.retry_review).plan_dry_run()
            print(f"  floor plans : {plan['images']} 2D images, {plan['to_generate']} to generate, {plan['cached']} cached")
            print(f"  {'engine' if plan.get('engine') == 'cv' else 'image models'}: {' -> '.join(plan['image_models'])}")
            for j in plan["jobs"]:
                warn = f"  WARN {'; '.join(j['warnings'])}" if j["warnings"] else ""
                made = f"  ({j['model']})" if j.get("model") and j["status"] != "new" else ""
                print(f"     [{j['status']:<12}] {j['label']:<40} {j['area'] or '':<14}{made}{warn}")
            ec = plan["estimated_calls"]
            print(f"  est. calls  : image {ec['image_min']}-{ec['image_max']}, "
                  f"text (spec + QA) {ec['text_min']}-{ec['text_max']}")
        if do_desc:
            st = DescriptionStage(cfg, homish, manifest, force=args.force)
            print(f"  description : {'cached' if st.is_cached() else '1 text call'} "
                  f"({len(st.facts)} fact fields)")
        return {"project": name, "dry_run": True}

    # the OpenCV engine needs no Vertex client; only the description stage and the vertex engine do
    needs_vertex = do_desc or (do_fp and cfg.floorplans["engine"] == "vertex" and not args.rerender)
    vertex = clients.get("vertex")
    if vertex is None and needs_vertex:
        from homish_enrich.gcp import VertexClient
        vertex = clients["vertex"] = VertexClient(cfg)

    if (existing := out_dir / "project.homish.json").exists() and args.rerender:
        homish = json.loads(existing.read_text(encoding="utf-8"))   # keep the other stage's results
    if do_fp:
        uploader = clients.get("uploader")
        if uploader is None:
            if args.local:
                from homish_enrich.storage import LocalUploader
                uploader = LocalUploader(out_dir / "homish_media")
            else:
                from homish_enrich.storage import GCSUploader
                uploader = clients["uploader"] = GCSUploader(cfg)
        stage = FloorPlanStage(cfg, homish, out_dir, manifest, vertex=vertex, uploader=uploader,
                               force=args.force, retry_review=args.retry_review)
        if args.rerender:
            log.info("%s: re-render reviewed floor plans", name)
            summary["floorplans"] = stage.rerender()
        else:
            log.info("%s: floor plans (%s engine)", name, cfg.floorplans["engine"])
            summary["floorplans"] = stage.run()
    if do_desc:
        log.info("%s: description", name)
        try:
            summary["description"] = DescriptionStage(cfg, homish, manifest, vertex=vertex, force=args.force).run()
        except Exception as e:  # noqa: BLE001
            log.exception("description failed")
            summary["description"] = {"status": "error", "problems": [f"{type(e).__name__}: {e}"]}

    if (summary.get("floorplans") or {}).get("stopped"):
        print(f"\nFloor plans stopped early: {summary['floorplans']['stopped']}\n"
              "Images not finished are retried automatically on the next run.")
    summary["seconds"] = round(time.time() - started, 1)
    summary["floorplan_engine"] = cfg.floorplans["engine"]
    if vertex is not None:
        summary["vertex_calls"] = copy.deepcopy(vertex.calls)
    if getattr(vertex, "unavailable", None):
        summary["image_models_skipped"] = dict(vertex.unavailable)
    homish.setdefault("meta", {})["enrichment"] = summary
    target = out_dir / "project.homish.json"
    target.write_text(json.dumps(homish, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Wrote %s  %s", target, {k: v for k, v in summary.items() if k in ("floorplans", "description")})
    return {"project": name, **summary}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Homish enrichment (Vertex AI floor plans + descriptions)")
    ap.add_argument("paths", nargs="*", help="project.json files, folders or globs")
    ap.add_argument("--config", help="path to enrich.config.toml")
    ap.add_argument("--only", choices=["floorplans", "description"])
    ap.add_argument("--dry-run", action="store_true", help="show what would run; no API calls")
    ap.add_argument("--force", action="store_true", help="ignore the manifest cache")
    ap.add_argument("--retry-review", action="store_true", help="regenerate images marked needs_review")
    ap.add_argument("--local", action="store_true", help="save finished images locally instead of uploading to GCS")
    ap.add_argument("--engine", choices=["cv", "vertex"], help="floor-plan engine (default: [floorplans] engine)")
    ap.add_argument("--debug", action="store_true", help="cv engine: write stage overlays for every plan")
    ap.add_argument("--rerender", action="store_true",
                    help="cv engine: re-render review/<key>/scene.json files marked reviewed, publish if QA passes")
    ap.add_argument("--check", action="store_true", help="verify the GCP setup and exit")
    ap.add_argument("--check-image", action="store_true", help="with --check: also test the image model (1 paid call)")
    ap.add_argument("--project-workers", type=int, default=2,
                    help="projects processed in parallel (default 2); API calls stay under [rate_limits]")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "google", "google_genai", "google.auth"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    if args.engine:
        cfg.floorplans["engine"] = args.engine
    if args.debug:
        cfg.cv["debug"] = True
    if args.rerender:
        if cfg.floorplans["engine"] != "cv":
            ap.error("--rerender works with the cv engine only")
        args.only = "floorplans"
    if args.check or args.check_image:
        return run_check(cfg, image_test=args.check_image)

    paths = expand(args.paths)
    if not paths:
        ap.error("give at least one project.json (or use --check)")
    clients: dict = {}
    if not args.dry_run:
        # one Vertex client (and its rate limiter + skipped-model list) shared by every project
        needs_vertex = args.only in (None, "description") or (
            cfg.floorplans["engine"] == "vertex" and not args.rerender)
        if needs_vertex:
            from homish_enrich.gcp import VertexClient
            clients["vertex"] = VertexClient(cfg)
        if not args.local and args.only in (None, "floorplans"):
            from homish_enrich.storage import GCSUploader
            clients["uploader"] = GCSUploader(cfg)

    def one(p: Path) -> bool:
        try:
            enrich_project(p, cfg, args, clients)
            return True
        except Exception as e:  # noqa: BLE001
            log.error("FAILED %s: %s: %s", p, type(e).__name__, e)
            log.debug("traceback", exc_info=True)
            return False

    workers = max(1, min(args.project_workers, len(paths)))
    if workers == 1:
        ok = [one(p) for p in paths]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            ok = list(pool.map(one, paths))
    failures = ok.count(False)
    if len(paths) > 1:
        log.info("done: %d projects, %d failed", len(paths), failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
