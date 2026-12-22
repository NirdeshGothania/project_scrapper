"""
Homish project bundle (format "homish-project-bundle", version 1): what the admin uploads on
Homish -> Manage Apartment Projects -> Import (as a folder or a .zip).

    manifest.json                       format, version, slug, source, counts, file list
    project.json                        the project record; every file is referenced as "bundle:<path>"
    images/gallery/exterior/NN-....jpg  exterior photos  } the only gallery categories Homish shows
    images/gallery/amenity/NN-....jpg   amenity photos   }
    images/floorplans/....png           Homish redraws (info strip + watermark), never the portal original
    images/floorplans_3d/...._axo.png   3D views of the redraws (axonometric / top), same strip + watermark
    models/floorplans/....glb           3D models of the redraws (glTF 2.0 binary)
    images/logos/project-....jpg        project logo
    images/logos/developer-....jpg      developer logo
    documents/brochure-....pdf          builder brochure

Homish uploads every referenced file to ImageKit and swaps the "bundle:" reference for the
ImageKit URL, so no portal link reaches the site. Portal-only data (third-party listings,
reviews, similar projects, articles, sellers, 3D viewer links, icons) is left out of the bundle.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .media import EXT, download, sniff_mime, slug

log = logging.getLogger("homish_enrich.bundle")

FORMAT = "homish-project-bundle"
VERSION = 1
REF = "bundle:"
MAX_GALLERY = 60
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024

# Same rules as Homish's importer (apps/buyer/lib/projects/import/adapters/acres99.ts)
CATEGORY_RULES = [
    (re.compile(r"outdoor|elevation|exterior|entrance|tower", re.I), "EXTERIOR"),
    (re.compile(r"facilit|amenit|club|pool|gym", re.I), "AMENITY"),
    (re.compile(r"demo|interior|living|bed|kitchen", re.I), "INTERIOR"),
    (re.compile(r"master", re.I), "MASTER_PLAN"),
    (re.compile(r"location", re.I), "LOCATION_PLAN"),
    (re.compile(r"highlight", re.I), "HIGHLIGHT"),
]
GALLERY = {"EXTERIOR": "Exterior", "AMENITY": "Amenities"}

# Never part of a bundle: portal listings / reviews / navigation / editorial (Homish shows its own).
STRIP_PATHS = [
    "homes_in_project", "community", "hero.rating", "hero.tags", "hero.media_count", "developer.other_projects",
    "developer.profile_url", "extras.similar_projects", "extras.articles", "extras.media.videos",
    "location.locality", "location.neighbourhood_summary", "overview.govt_charges",
    "overview.documents.payment_plan_pdf", "overview.description_source", "recent_transactions.preview_image",
    "meta.sections_status",
]
PORTAL_URL = re.compile(r"^(?:https?:)?//(?:[\w-]+\.)*(?:99acres\.com|ytimg\.com|youtube\.com|youtu\.be)\b", re.I)


def media_category(label: str | None) -> str:
    for rx, cat in CATEGORY_RULES:
        if label and rx.search(label):
            return cat
    return "EXTERIOR"


def is_ref(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(REF)


def collect_refs(obj: Any) -> list[str]:
    """Every "bundle:<path>" string in a JSON value, in document order, without duplicates."""
    out: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif is_ref(o) and o not in out:
            out.append(o)
    walk(obj)
    return out


class BundleWriter:
    """Writes files under the bundle folder and hands back their "bundle:<path>" reference. Thread-safe."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()

    def path(self, ref_or_rel: str) -> Path:
        rel = ref_or_rel[len(REF):] if is_ref(ref_or_rel) else ref_or_rel
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"path escapes the bundle: {rel}")
        return p

    def write(self, data: bytes, rel_path: str, content_type: str | None = None) -> str:  # noqa: ARG002
        p = self.path(rel_path)
        with self._lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            if not (p.exists() and p.read_bytes() == data):
                p.write_bytes(data)
        return REF + rel_path

    def exists(self, ref: str | None) -> bool:
        if not ref:
            return False
        try:
            return self.path(ref).is_file()
        except ValueError:
            return False


def _delete(obj: dict, path: str):
    keys = path.split(".")
    cur: Any = obj
    for k in keys[:-1]:
        cur = cur.get(k) if isinstance(cur, dict) else None
    if isinstance(cur, dict):
        cur.pop(keys[-1], None)


def scrub_portal_urls(obj: Any, keep: set[int] | None = None) -> int:
    """Null every string that is a portal URL (99acres / YouTube); returns how many were removed."""
    removed = 0

    def walk(o):
        nonlocal removed
        items = o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, list) else ()
        for k, v in list(items):
            if isinstance(v, str) and PORTAL_URL.match(v.strip()):
                o[k] = None
                removed += 1
            elif isinstance(v, (dict, list)):
                walk(v)
    walk(obj)
    return removed


def strip_links(html: str | None) -> str | None:
    """Description HTML: keep the anchor text, drop the link (portal links point back to the portal)."""
    if not html:
        return html
    return re.sub(r"</?a\b[^>]*>", "", html, flags=re.I)


def project_slug(record: dict, fallback: str = "project") -> str:
    hero = record.get("hero") or {}
    return slug(" ".join(x for x in (hero.get("project_name"), hero.get("locality")) if x) or fallback, 80)


class BundleBuilder:
    def __init__(self, record: dict, writer: BundleWriter, slug_: str, fetch: Callable[..., bytes] = download,
                 workers: int = 4):
        self.src, self.writer, self.slug, self.fetch, self.workers = record, writer, slug_, fetch, max(1, workers)
        self.problems: list[str] = []

    # ------------------------------------------------------------------ downloads
    def _get(self, url: str, kinds: tuple[str, ...], limit: int) -> tuple[bytes, str] | None:
        try:
            data = self.fetch(url, max_bytes=limit)
        except Exception as e:  # noqa: BLE001 - a missing photo must not stop the bundle
            self.problems.append(f"download failed: {url} ({str(e)[:120]})")
            return None
        mime = sniff_mime(data)
        if mime is None or not mime.startswith(kinds):
            self.problems.append(f"not an accepted file type: {url}")
            return None
        return data, mime

    def _gallery(self, rec: dict) -> dict[str, int]:
        groups = (((rec.get("extras") or {}).get("media") or {}).get("images")) or []
        by_url: dict[str, dict] = {}
        for g in groups:
            gcat = media_category(g.get("category"))
            for it in g.get("items") or []:
                url = it.get("url")
                if not url or url in by_url:
                    continue
                cat = media_category(it.get("name")) if gcat == "EXTERIOR" else gcat
                by_url[url] = {"category": cat, "name": it.get("name"), "alt": it.get("alt")}
        hero = [h for h in (rec.get("hero") or {}).get("hero_gallery") or []
                if h.get("url") and not re.search(r"youtu", h["url"], re.I)]
        for h in hero:
            by_url.setdefault(h["url"], {"category": "EXTERIOR", "name": None, "alt": h.get("alt")})
        wanted = [(u, m) for u, m in by_url.items() if m["category"] in GALLERY][:MAX_GALLERY]

        def fetch(item):
            return item, self._get(item[0], ("image/",), MAX_IMAGE_BYTES)
        refs: dict[str, str] = {}
        seen_sha: dict[str, str] = {}
        index = {c: 0 for c in GALLERY}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for (url, meta), got in pool.map(fetch, wanted):            # map keeps the source order
                if not got:
                    continue
                data, mime = got
                sha = hashlib.sha256(data).hexdigest()
                if sha in seen_sha:                                     # same photo under two URLs
                    refs[url] = seen_sha[sha]
                    continue
                index[meta["category"]] += 1
                folder = meta["category"].lower()
                name = f"{index[meta['category']]:02d}-{slug(meta['name'] or meta['alt'], 40)}-{sha[:8]}.{EXT[mime]}"
                refs[url] = seen_sha[sha] = self.writer.write(data, f"images/gallery/{folder}/{name}", mime)

        out_groups: dict[str, list] = {c: [] for c in GALLERY}
        for url, meta in wanted:
            if url in refs and not any(i["url"] == refs[url] for i in out_groups[meta["category"]]):
                out_groups[meta["category"]].append({"name": meta["name"], "alt": meta["alt"], "url": refs[url]})
        rec.setdefault("extras", {}).setdefault("media", {})["images"] = [
            {"category": GALLERY[c], "items": items} for c, items in out_groups.items() if items]
        rec.setdefault("hero", {})["hero_gallery"] = [{"alt": h.get("alt"), "url": refs[h["url"]]} for h in hero if h["url"] in refs]
        return {"exterior": len(out_groups["EXTERIOR"]), "amenity": len(out_groups["AMENITY"])}

    def _single(self, url: str | None, folder: str, stem: str, kinds: tuple[str, ...], limit: int) -> str | None:
        if not url or is_ref(url):
            return url if is_ref(url) and self.writer.exists(url) else None
        got = self._get(url, kinds, limit)
        if not got:
            return None
        data, mime = got
        return self.writer.write(data, f"{folder}/{stem}-{hashlib.sha256(data).hexdigest()[:8]}.{EXT[mime]}", mime)

    # ------------------------------------------------------------------ floor plans
    @staticmethod
    def _floorplans(rec: dict) -> dict[str, int]:
        counts = {"total": 0, "published": 0, "needs_check": 0, "without_image": 0, "views_3d": 0, "models_3d": 0}
        for plan in (rec.get("floor_plans") or {}).get("plans") or []:
            images = []
            images_3d = []
            for img in plan.get("images_2d") or []:
                h = img.get("homish") or {}
                counts["total"] += 1
                r3 = h.get("render_3d") or {}
                if h.get("ref") and h.get("status") in ("published", "needs_check") and r3.get("views"):
                    for v in r3["views"]:
                        item3 = {"name": img.get("name"), "view": v.get("view"), "url": v.get("ref"),
                                 "width": v.get("width"), "height": v.get("height"),
                                 "alt": f"3D {'top view' if v.get('view') == 'top' else 'view'} - "
                                        f"{h.get('alt') or img.get('alt') or 'floor plan'}",
                                 "caption": h.get("caption"), "model_url": r3.get("model_ref"),
                                 "qa_status": h["status"] if r3.get("status") == "ok" else "needs_check"}
                        images_3d.append(item3)
                        counts["views_3d"] += 1
                    counts["models_3d"] += 1 if r3.get("model_ref") else 0
                item = {"name": img.get("name"), "alt": h.get("alt") or img.get("alt"), "caption": h.get("caption")}
                if h.get("ref") and h.get("status") in ("published", "needs_check"):
                    item.update(url=h["ref"], width=h.get("width"), height=h.get("height"), qa_status=h["status"])
                    if h["status"] == "needs_check":
                        item["qa_reasons"] = list(h.get("reasons") or [])[:5]
                    if h.get("rooms"):
                        item["rooms"] = h["rooms"]
                    counts[h["status"]] += 1
                else:
                    item["qa_status"] = h.get("status") or "not_processed"
                    counts["without_image"] += 1
                images.append(item)
            plan["images_2d"] = images
            # the portal's 3D images are its own hosted viewers and never kept; these are Homish's 3D renders
            # of the redraw (+ a glTF model for an interactive viewer)
            plan["images_3d"] = images_3d
            plan.pop("sellers", None)
        return counts

    # ------------------------------------------------------------------ build
    def build(self) -> dict:
        rec = copy.deepcopy(self.src)
        for p in STRIP_PATHS:
            _delete(rec, p)
        ov = rec.setdefault("overview", {})
        ov["description"] = strip_links(ov.get("description"))
        for g in (rec.get("amenities") or {}).get("groups") or []:
            for it in g.get("items") or []:
                it.pop("icon", None)

        gallery = self._gallery(rec)
        hero = rec.setdefault("hero", {})
        hero["logo"] = self._single(hero.get("logo"), "images/logos", "project", ("image/",), MAX_IMAGE_BYTES)
        dev = rec.setdefault("developer", {})
        dev["logo"] = self._single(dev.get("logo"), "images/logos", "developer", ("image/",), MAX_IMAGE_BYTES)
        docs = ov.setdefault("documents", {})
        docs["brochure_pdf"] = self._single(docs.get("brochure_pdf"), "documents", "brochure", ("application/pdf",),
                                            MAX_DOCUMENT_BYTES)
        floorplans = self._floorplans(rec)

        meta = rec.setdefault("meta", {})
        source_url = meta.get("url")
        scrubbed = scrub_portal_urls(rec)
        meta["url"] = source_url                            # the source reference stays (dedupe), never shown
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta["bundle"] = {"format": FORMAT, "version": VERSION, "slug": self.slug, "created_at": created}

        project_bytes = json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8")
        self.writer.write(project_bytes, "project.json", "application/json")
        refs = collect_refs(rec)
        files = []
        for ref in refs:
            p = self.writer.path(ref)
            if not p.is_file():
                self.problems.append(f"missing file for {ref}")
                continue
            data = p.read_bytes()
            rel = ref[len(REF):]
            files.append({"path": rel, "role": rel.split("/")[1] if rel.startswith("images/") else rel.split("/")[0],
                          "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                          "content_type": sniff_mime(data) or "application/octet-stream"})
        desc_meta = ov.get("description_meta") or {}
        manifest = {
            "format": FORMAT, "version": VERSION, "slug": self.slug,
            "project_name": hero.get("project_name"), "created_at": created,
            "source": {"site": meta.get("source"), "project_id": meta.get("project_id"), "url": source_url,
                       "scraped_at": meta.get("scraped_at")},
            "counts": {"gallery_exterior": gallery["exterior"], "gallery_amenity": gallery["amenity"],
                       "floorplans": floorplans, "logos": sum(1 for x in (hero["logo"], dev["logo"]) if x),
                       "brochure": 1 if docs["brochure_pdf"] else 0, "portal_links_removed": scrubbed},
            "description": "generated" if desc_meta.get("fact_check") == "pass" else "original",
            "files": files,
            "problems": self.problems,
        }
        self.writer.write(json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"), "manifest.json",
                          "application/json")
        self._prune({f["path"] for f in files} | {"project.json", "manifest.json"})
        return manifest

    def _prune(self, keep: set[str]):
        """Remove files an earlier run left behind (other hashes / dropped photos)."""
        root = self.writer.root
        for p in sorted(root.rglob("*"), reverse=True):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in keep:
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()


def write_zip(bundle_dir: Path, zip_path: Path) -> Path:
    """Zip the bundle folder (files at the zip root). Images are stored, JSON is compressed."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w") as zf:
        for p in sorted(Path(bundle_dir).rglob("*")):
            if p.is_file():
                rel = p.relative_to(bundle_dir).as_posix()
                method = zipfile.ZIP_DEFLATED if p.suffix in (".json", ".svg") else zipfile.ZIP_STORED
                zf.write(p, rel, compress_type=method)
    tmp.replace(zip_path)
    return zip_path
