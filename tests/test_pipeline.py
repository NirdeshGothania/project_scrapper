"""
Offline tests for the upload bundle and the scrape -> enrich -> bundle pipeline.
No browser, no network, no Google Cloud: the scraper, downloads and Vertex are faked.

    python -m unittest tests.test_pipeline -v
"""

from __future__ import annotations

import copy
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from PIL import Image  # noqa: E402

from homish_enrich import floorplans as fp_mod  # noqa: E402
from homish_enrich.bundle import (FORMAT, REF, BundleBuilder, BundleWriter, collect_refs, media_category,  # noqa: E402
                                  project_slug, scrub_portal_urls, write_zip)
from homish_enrich.config import load_config  # noqa: E402
from pipeline import Options, Pipeline, project_key, read_urls  # noqa: E402

URL = "https://www.99acres.com/prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172"
URL2 = "https://www.99acres.com/prestige-falcon-city-kanakapura-road-bangalore-south-npxid-r33066"
CDN = "https://newprojects.99acres.com/projects/prestige/shantiniketan"


def jpeg(color=(200, 30, 30), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def png(color=(10, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color).save(buf, "PNG")
    return buf.getvalue()


PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF"


class FakeFetch:
    def __init__(self, files: dict[str, bytes]):
        self.files, self.calls = files, []
        self._lock = threading.Lock()

    def __call__(self, url, max_bytes=None, **_):
        with self._lock:
            self.calls.append(url)
        if url not in self.files:
            raise RuntimeError("HTTP 404")
        data = self.files[url]
        if max_bytes and len(data) > max_bytes:
            raise ValueError("too large")
        return data


def scraped_record(name="Prestige Shantiniketan", url=URL) -> dict:
    """A scraped 99acres-structured record (what NinetyNineAcresScraper.scrape returns), with no floor plans."""
    return {
        "meta": {"source": "99acres", "url": url, "project_id": "4172", "scraped_at": "2026-11-29T10:00:00+00:00",
                 "sections_status": {"listings": "ok"}},
        "hero": {"project_name": name, "builder": "Prestige Group", "locality": "Whitefield", "city": "Bangalore East",
                 "logo": f"{CDN}/pro.jpg", "rating": {"overall": 4.5}, "tags": ["RERA"],
                 "hero_gallery": [{"alt": "Elevation", "url": f"{CDN}/elev_O.jpg"},
                                  {"alt": None, "url": "https://www.youtube.com/watch?v=Wpx0_11_1QE"}]},
        "overview": {"description": '<p>Great homes. See <a href="https://www.99acres.com/x">more</a>.</p>',
                     "documents": {"brochure_pdf": "https://imagecdn.99acres.com/media1/brochure.pdf",
                                   "payment_plan_pdf": "https://imagecdn.99acres.com/pp.pdf", "brochure_pages": 26},
                     "govt_charges": {"scope": "x"}},
        "location": {"latitude": 12.98, "longitude": 77.72, "locality": {"overview_url": "https://www.99acres.com/l"},
                     "neighbourhood_summary": "portal text"},
        "homes_in_project": {"buy": {"count": 3, "listings": [{"url": "https://www.99acres.com/p1"}]}},
        "community": {"total_reviews": 114, "reviews": [{"author": "someone"}]},
        "amenities": {"groups": [{"category": "Sports", "items": [{"name": "Pool", "icon": "https://static.99acres.com/i.png"}]}]},
        "developer": {"name": "Prestige Group", "logo": f"{CDN}/dev.jpg", "profile_url": "https://www.99acres.com/dev",
                      "other_projects": [{"name": "Other"}]},
        "floor_plans": {"plans": []},
        "recent_transactions": {"rows": [{"registry_date": "2026-01-10", "agreement_price_inr": 25000000, "check": "ok"}],
                                "preview_image": "C:/tmp/registry_preview.png"},
        "extras": {
            "media": {
                "images": [
                    {"category": "Outdoors", "items": [
                        {"name": "Elevation", "alt": "Elevation", "url": f"{CDN}/elev_O.jpg", "thumb": f"{CDN}/elev_sm.jpg"},
                        {"name": "Tower View", "alt": "Towers", "url": f"{CDN}/tower_O.jpg"},
                        {"name": "Same photo again", "alt": "dup", "url": f"{CDN}/elev_copy_O.jpg"}]},
                    {"category": "Facilities", "items": [{"name": "Pool", "alt": "Pool", "url": f"{CDN}/pool.jpg"}]},
                    {"category": "Demo Flat", "items": [{"name": "Living Room", "url": f"{CDN}/living.jpg"}]},
                    {"category": "Master Plan", "items": [{"name": "Master Plan", "url": f"{CDN}/master.jpg"}]},
                ],
                "videos": [{"title": "Walkthrough", "url": "https://www.youtube.com/watch?v=abc"}],
            },
            "similar_projects": [{"name": "Other", "url": "https://www.99acres.com/o"}],
            "articles": [{"title": "News"}],
            "banks_approved": [{"name": "HDFC"}],
        },
        "faqs": [{"question": "Is it ready to move?", "answer": "Yes"}],
    }


def files_for_record() -> dict[str, bytes]:
    elev = jpeg((200, 30, 30))
    return {f"{CDN}/elev_O.jpg": elev, f"{CDN}/elev_copy_O.jpg": elev, f"{CDN}/tower_O.jpg": jpeg((30, 200, 30)),
            f"{CDN}/pool.jpg": jpeg((30, 30, 200)), f"{CDN}/living.jpg": jpeg(), f"{CDN}/master.jpg": jpeg(),
            f"{CDN}/pro.jpg": png((1, 2, 3)), f"{CDN}/dev.jpg": png((4, 5, 6)),
            "https://imagecdn.99acres.com/media1/brochure.pdf": PDF}


def enriched_plans(writer: BundleWriter) -> list[dict]:
    """Floor plans as the floor-plan stage leaves them (homish section with bundle refs)."""
    ok = writer.write(png((9, 9, 9)), "images/floorplans/2bhk-2t-1165sqft-type9_aaaa1111.png")
    check = writer.write(png((8, 8, 8)), "images/floorplans/3bhk-1611sqft-type5_bbbb2222.png")
    base = {"config": "2 BHK Apartment", "bedrooms": 2, "area_sqft": 1165, "sellers": [{"name": "Dealer"}],
            "images_3d": [{"image": "https://projectcdn.99acres.com/3D/a.jpg", "viewer_url": "https://www.99acres.com/v"}]}
    return [
        {**base, "id": "p1", "images_2d": [{"name": "2BHK+2T (9), Super Area : 1165 sqft", "alt": "a", "url": f"{CDN}/p1.jpg",
                                            "homish": {"status": "published", "ref": ok, "alt": "2 BHK plan", "caption": "2 BHK",
                                                       "width": 1200, "height": 900, "reasons": []}}]},
        {**base, "id": "p2", "bedrooms": 3, "images_2d": [{"name": "3BHK (5), Super Area : 1611 sqft", "url": f"{CDN}/p2.jpg",
                                                           "homish": {"status": "needs_check", "ref": check,
                                                                      "reasons": ["source_details_mismatch", "original shows 2 toilets"]}}]},
        {**base, "id": "p3", "images_2d": [{"name": "4BHK (7), Super Area : 2912 sqft", "url": f"{CDN}/p3.jpg",
                                            "homish": {"status": "unusable", "ref": None, "reasons": ["no walls found"]}}]},
    ]


class HelpersTest(unittest.TestCase):
    def test_project_key_and_url_list(self):
        self.assertEqual(project_key(URL), "prestige-shantiniketan-whitefield-bangalore-east-r4172")
        self.assertEqual(project_key(URL + "?src=x"), "prestige-shantiniketan-whitefield-bangalore-east-r4172")
        self.assertIsNone(project_key("https://example.com/foo"))
        tmp = Path(tempfile.mkdtemp())
        try:
            f = tmp / "links.txt"
            f.write_text(f"# batch 1\n{URL}\n\n{URL2}  # falcon\n{URL}?again=1\n", encoding="utf-8")
            self.assertEqual(read_urls([URL2], f), [URL2, URL])               # deduped by project, order kept
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_csv_links_file(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            f = tmp / "batch.csv"   # Excel-style: BOM, a header, an extra column, a blank row
            f.write_bytes(("\ufeffName,Links\nShantiniketan," + URL + "\n,\nFalcon," + URL2 + "\nDup," + URL
                           + "?x=1\n").encode("utf-8"))
            self.assertEqual(read_urls([], f), [URL, URL2])
            g = tmp / "plain.csv"   # header "Links" only
            g.write_text(f"Links\n{URL2}\n{URL}\n", encoding="utf-8")
            self.assertEqual(read_urls([], [f, g]), [URL, URL2])              # several files, deduped
            h = tmp / "noheader.csv"
            h.write_text(f"{URL}\n{URL2}\n", encoding="utf-8")
            self.assertEqual(read_urls([], h), [URL, URL2])
            with self.assertRaises(FileNotFoundError):
                read_urls([], tmp / "missing.csv")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_split_links(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from split_links import reason, split
        parts = split(list(range(709)), 7)
        self.assertEqual([len(p) for p in parts], [102, 102, 101, 101, 101, 101, 101])
        self.assertEqual(sum(parts, []), list(range(709)))
        self.assertIn("resale", reason("https://www.99acres.com/x-resale-in-y-bangalore-east-902512-npffid"))
        self.assertIn("rental", reason("https://www.99acres.com/x-for-rent-in-y-76084-rnpffid"))

    def test_category_rules_match_the_homish_importer(self):
        self.assertEqual(media_category("Outdoors"), "EXTERIOR")
        self.assertEqual(media_category("Facilities"), "AMENITY")
        self.assertEqual(media_category("Demo Flat"), "INTERIOR")
        self.assertEqual(media_category("Master Plan"), "MASTER_PLAN")
        self.assertEqual(media_category(None), "EXTERIOR")

    def test_scrub_and_refs(self):
        data = {"a": "https://www.99acres.com/x", "b": ["//projectcdn.99acres.com/y.jpg", "keep me"],
                "c": {"d": "https://img.youtube.com/vi/x/0.jpg", "e": "bundle:images/a.jpg"},
                "f": "https://maps.google.com/?q=1,2"}
        self.assertEqual(scrub_portal_urls(data), 3)
        self.assertEqual(data["b"], [None, "keep me"])
        self.assertEqual(data["f"], "https://maps.google.com/?q=1,2")
        self.assertEqual(collect_refs(data), ["bundle:images/a.jpg"])

    def test_writer_rejects_paths_outside_the_bundle(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            w = BundleWriter(tmp / "b")
            with self.assertRaises(ValueError):
                w.write(b"x", "../evil.txt")
            self.assertFalse(w.exists("bundle:../evil.txt"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class BundleBuilderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.writer = BundleWriter(self.tmp / "bundle")
        self.fetch = FakeFetch(files_for_record())
        self.rec = scraped_record()
        self.rec["floor_plans"]["plans"] = enriched_plans(self.writer)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, rec=None):
        return BundleBuilder(rec or self.rec, self.writer, project_slug(rec or self.rec), fetch=self.fetch, workers=3).build()

    def project(self) -> dict:
        return json.loads((self.tmp / "bundle" / "project.json").read_text(encoding="utf-8"))

    def test_layout_and_manifest(self):
        m = self.build()
        self.assertEqual((m["format"], m["version"], m["slug"]), (FORMAT, 1, "prestige-shantiniketan-whitefield"))
        paths = sorted(f["path"] for f in m["files"])
        self.assertEqual([p.split("/")[0:3] for p in paths if p.startswith("images/gallery")],
                         [["images", "gallery", "amenity"], ["images", "gallery", "exterior"], ["images", "gallery", "exterior"]])
        self.assertTrue(any(p.startswith("images/logos/project-") for p in paths))
        self.assertTrue(any(p.startswith("images/logos/developer-") for p in paths))
        self.assertTrue(any(p.startswith("documents/brochure-") and p.endswith(".pdf") for p in paths))
        self.assertEqual(len([p for p in paths if p.startswith("images/floorplans/")]), 2)
        c = m["counts"]
        self.assertEqual((c["gallery_exterior"], c["gallery_amenity"], c["logos"], c["brochure"]), (2, 1, 2, 1))
        self.assertEqual(c["floorplans"], {"total": 3, "published": 1, "needs_check": 1, "without_image": 1})
        self.assertEqual(m["problems"], [])
        for f in m["files"]:
            self.assertTrue((self.tmp / "bundle" / f["path"]).is_file(), f["path"])
            self.assertEqual(len(f["sha256"]), 64)
        roles = {f["role"] for f in m["files"]}
        self.assertEqual(roles, {"gallery", "floorplans", "logos", "documents"})

    def test_only_exterior_and_amenity_photos_are_downloaded(self):
        self.build()
        fetched = set(self.fetch.calls)
        self.assertNotIn(f"{CDN}/living.jpg", fetched)
        self.assertNotIn(f"{CDN}/master.jpg", fetched)
        self.assertFalse(any("youtube" in u for u in fetched))
        self.assertNotIn("https://imagecdn.99acres.com/pp.pdf", fetched)            # payment plan is not bundled

    def test_project_json_has_no_portal_links_or_portal_sections(self):
        self.build()
        p = self.project()
        text = json.dumps(p)
        self.assertEqual(text.count("99acres.com"), 1)                            # meta.url only (dedupe, never shown)
        self.assertEqual(p["meta"]["url"], URL)
        self.assertNotIn("youtube", text)
        for gone in ("homes_in_project", "community"):
            self.assertNotIn(gone, p)
        self.assertNotIn("rating", p["hero"])
        self.assertNotIn("other_projects", p["developer"])
        self.assertNotIn("similar_projects", p["extras"])
        self.assertNotIn("videos", p["extras"]["media"])
        self.assertNotIn("payment_plan_pdf", p["overview"]["documents"])
        self.assertNotIn("preview_image", p["recent_transactions"])
        self.assertNotIn("icon", p["amenities"]["groups"][0]["items"][0])
        self.assertNotIn("<a", p["overview"]["description"])
        self.assertIn("more", p["overview"]["description"])
        self.assertEqual(p["meta"]["bundle"]["format"], FORMAT)
        self.assertEqual(len(p["recent_transactions"]["rows"]), 1)                # registry rows kept (OCR'd data)

    def test_every_reference_resolves_and_galleries_share_files(self):
        self.build()
        p = self.project()
        refs = collect_refs(p)
        self.assertTrue(refs)
        for ref in refs:
            self.assertTrue(self.writer.exists(ref), ref)
        groups = {g["category"]: g["items"] for g in p["extras"]["media"]["images"]}
        self.assertEqual(set(groups), {"Exterior", "Amenities"})
        self.assertEqual(len(groups["Exterior"]), 2)                               # duplicate photo collapsed
        self.assertEqual(p["hero"]["hero_gallery"], [{"alt": "Elevation", "url": groups["Exterior"][0]["url"]}])
        self.assertTrue(p["hero"]["logo"].startswith(REF + "images/logos/project-"))
        self.assertTrue(p["overview"]["documents"]["brochure_pdf"].startswith(REF + "documents/brochure-"))

    def test_floor_plans_carry_qa_status_and_no_portal_images(self):
        self.build()
        plans = self.project()["floor_plans"]["plans"]
        p1, p2, p3 = (pl["images_2d"][0] for pl in plans)
        self.assertEqual((p1["qa_status"], p1["url"][:len(REF)]), ("published", REF))
        self.assertEqual(p1["name"], "2BHK+2T (9), Super Area : 1165 sqft")       # Homish parses BHK / area from it
        self.assertEqual(p2["qa_status"], "needs_check")
        self.assertIn("source_details_mismatch", p2["qa_reasons"])
        self.assertEqual(p3["qa_status"], "unusable")
        self.assertNotIn("url", p3)
        for pl in plans:
            self.assertEqual(pl["images_3d"], [])
            self.assertNotIn("sellers", pl)

    def test_failed_downloads_are_reported_and_left_out(self):
        del self.fetch.files[f"{CDN}/pool.jpg"]
        self.fetch.files["https://imagecdn.99acres.com/media1/brochure.pdf"] = b"<html>not a pdf</html>"
        m = self.build()
        self.assertEqual((m["counts"]["gallery_amenity"], m["counts"]["brochure"]), (0, 0))
        self.assertEqual(len(m["problems"]), 2, m["problems"])
        p = self.project()
        self.assertIsNone(p["overview"]["documents"]["brochure_pdf"])
        self.assertEqual([g["category"] for g in p["extras"]["media"]["images"]], ["Exterior"])

    def test_rebuild_prunes_files_from_an_earlier_run(self):
        self.build()
        stale = self.tmp / "bundle" / "images" / "gallery" / "exterior" / "99-old-deadbeef.jpg"
        stale.write_bytes(jpeg())
        self.build()
        self.assertFalse(stale.exists())

    def test_zip_has_the_bundle_at_its_root(self):
        m = self.build()
        z = write_zip(self.tmp / "bundle", self.tmp / "out" / "p.zip")
        with zipfile.ZipFile(z) as zf:
            names = set(zf.namelist())
            self.assertIn("manifest.json", names)
            self.assertIn("project.json", names)
            self.assertEqual({f["path"] for f in m["files"]} - names, set())
            self.assertEqual(json.loads(zf.read("manifest.json"))["slug"], m["slug"])


class FakeScraper:
    def __init__(self, log: list, fail_for: set[str] = frozenset(), delay: float = 0.3):
        self.log, self.fail_for, self.delay = log, fail_for, delay

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def scrape(self, url, out_dir, save_raw=True):
        self.log.append(("start", url, time.monotonic()))
        time.sleep(self.delay)
        if url in self.fail_for:
            raise RuntimeError("Page did not expose window.__initialData__")
        (Path(out_dir) / "raw").mkdir(parents=True, exist_ok=True)
        rec = scraped_record("Prestige Falcon City" if "falcon" in url else "Prestige Shantiniketan", url)
        rec["floor_plans"]["plans"] = [{"id": "plan1", "config": "2 BHK Apartment", "bedrooms": 2, "area_sqft": 1165.0,
                                        "area_type": "Super Built-up Area", "area_label": "1165 sq.ft.",
                                        "images_2d": [{"name": "2BHK+1T (9), Super Area : 1165 sqft (108.23 sqm), Apartment",
                                                       "alt": "x", "url": f"{CDN}/plan1.jpg"}]}]
        self.log.append(("end", url, time.monotonic()))
        return rec


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_cv import synthetic_prestige_plan
        cls.plan_src, _ = synthetic_prestige_plan()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config()
        self.cfg.floorplans.update(concurrency=1)
        self._orig = fp_mod.download
        fp_mod.download = lambda url, retries=3: self.plan_src
        self.log: list = []

    def tearDown(self):
        fp_mod.download = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def pipe(self, fail_for=frozenset(), vertex=None, **opts):
        o = Options(out=self.tmp / "out", workers=2, description=vertex is not None, **opts)
        return Pipeline(self.cfg, o, scraper_factory=lambda: FakeScraper(self.log, fail_for),
                        fetch=FakeFetch(files_for_record()), vertex=vertex)

    def test_parallel_projects_each_get_a_bundle_and_zip(self):
        results = self.pipe().run([URL, URL2])
        self.assertEqual([r["status"] for r in results], ["ok", "ok"], results)
        starts = [t for kind, _, t in self.log if kind == "start"]
        ends = [t for kind, _, t in self.log if kind == "end"]
        self.assertLess(max(starts), min(ends))                                   # both scrapes ran at once
        for r in results:
            root = self.tmp / "out" / r["key"]
            self.assertTrue((root / "bundle" / "manifest.json").exists())
            self.assertTrue((self.tmp / "out" / "final_output" / f"{r['key']}.zip").exists())
            self.assertFalse((root / f"{r['key']}.zip").exists())
            self.assertEqual(r["zip"], str(self.tmp / "out" / "final_output" / f"{r['key']}.zip"))
            self.assertTrue((root / "work" / "project.scraped.json").exists())
            self.assertTrue((root / "work" / "project.enriched.json").exists())
            self.assertFalse((root / "review").exists())
            self.assertFalse((root / "work" / "review").exists())
            plan = json.loads((root / "bundle" / "project.json").read_text(encoding="utf-8"))["floor_plans"]["plans"][0]
            self.assertTrue(plan["images_2d"][0]["url"].startswith("bundle:images/floorplans/"))
            self.assertEqual(r["description"], "skipped")
        self.assertEqual({r["project"] for r in results}, {"Prestige Shantiniketan", "Prestige Falcon City"})
        report = next((self.tmp / "out" / "runs").glob("run-*.json"))
        self.assertEqual(len(json.loads(report.read_text(encoding="utf-8"))["projects"]), 2)

    def test_one_failure_does_not_stop_the_others(self):
        results = self.pipe(fail_for={URL2}).run([URL, URL2, "https://example.com/not-a-project"])
        status = {r["url"]: r for r in results}
        self.assertEqual(status[URL]["status"], "ok")
        self.assertEqual(status[URL2]["status"], "failed")
        self.assertIn("scrape:", status[URL2]["error"])
        self.assertIn("not a 99acres project link", status["https://example.com/not-a-project"]["error"])

    def test_reuse_scrape_skips_the_browser(self):
        self.pipe().run([URL])
        self.log.clear()
        results = self.pipe(reuse_scrape=True).run([URL])
        self.assertEqual((results[0]["status"], self.log), ("ok", []))

    def test_resume_skips_finished_projects_and_continues_interrupted_ones(self):
        results = self.pipe(fail_for={URL2}).run([URL, URL2])
        self.assertEqual([r["status"] for r in results], ["ok", "failed"])
        key = project_key(URL)
        self.assertTrue((self.tmp / "out" / key / "work" / "done.json").exists())
        report = json.loads(sorted((self.tmp / "out" / "runs").glob("run-*.json"))[-1].read_text(encoding="utf-8"))
        self.assertEqual((report["state"], report["finished"], report["total"]), ("finished", 2, 2))

        # a run that died after URL2's scrape: its record is on disk but it has no done marker
        self.pipe().scrape(URL2, __import__("pipeline").ProjectPaths(self.tmp / "out", project_key(URL2)))
        self.log.clear()
        results = self.pipe(resume=True).run([URL, URL2])
        self.assertEqual([r["status"] for r in results], ["ok", "ok"], results)
        self.assertTrue(results[0].get("skipped"))                       # finished earlier: not touched
        self.assertFalse(results[1].get("skipped"))
        self.assertEqual(self.log, [])                                   # neither project opened the browser

        self.log.clear()
        self.pipe(resume=False).run([URL])                               # --redo: processed again
        self.assertTrue(self.log)

    def test_report_is_saved_after_each_project(self):
        seen = []
        pipe = self.pipe()
        pipe.opts.workers = 1
        orig = pipe.process

        def spy(url):
            seen.extend(json.loads(p.read_text(encoding="utf-8"))["finished"]
                        for p in (self.tmp / "out" / "runs").glob("run-*.json"))
            return orig(url)
        pipe.process = spy
        pipe.run([URL, URL2])
        self.assertEqual(seen, [0, 1])                                   # on disk before the next project

    def test_description_uses_vertex_only_for_the_text(self):
        from test_enrich import GOOD_DESC, FakeVertex
        rec = scraped_record()
        # the fact check only accepts numbers that are in the facts: give the fake a matching record
        rec.update({k: v for k, v in json.loads(json.dumps(__import__("test_enrich").RECORD)).items()
                    if k in ("hero", "overview", "location", "amenities", "community")})
        v = FakeVertex(description=GOOD_DESC)
        pipe = self.pipe(vertex=v)
        paths_rec = copy.deepcopy(rec)
        pipe.scraper_factory = lambda: type("S", (), {"__enter__": lambda s: s, "__exit__": lambda s, *a: False,
                                                      "scrape": lambda s, url, out, save_raw=True: copy.deepcopy(paths_rec)})()
        results = pipe.run([URL])
        self.assertEqual(results[0]["description"], "published", results)
        self.assertEqual(v.calls, {"text": 1})
        manifest = json.loads((self.tmp / "out" / results[0]["key"] / "bundle" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["description"], "generated")

    def test_no_vertex_credentials_falls_back_to_the_scraped_text(self):
        import homish_enrich.gcp as gcp
        orig = gcp.VertexClient
        gcp.VertexClient = lambda cfg: (_ for _ in ()).throw(RuntimeError("no Application Default Credentials"))
        try:
            o = Options(out=self.tmp / "out", workers=1, description=True)
            results = Pipeline(self.cfg, o, scraper_factory=lambda: FakeScraper(self.log),
                               fetch=FakeFetch(files_for_record())).run([URL])
        finally:
            gcp.VertexClient = orig
        self.assertEqual((results[0]["status"], results[0]["description"]), ("ok", "skipped"))

    def test_enrich_cli_rebuilds_from_an_earlier_scrape(self):
        import enrich
        self.pipe().run([URL])
        key = project_key(URL)
        bundle = self.tmp / "out" / key / "bundle"
        shutil.rmtree(bundle)
        rec = json.loads((self.tmp / "out" / key / "work" / "project.scraped.json").read_text(encoding="utf-8"))
        for k in ("hero", "developer", "overview", "extras"):                      # nothing to download in this test
            rec.pop(k, None)
        (self.tmp / "out" / key / "work" / "project.scraped.json").write_text(json.dumps(rec), encoding="utf-8")
        rc = enrich.main([str(self.tmp / "out" / key), "--no-description"])
        self.assertEqual(rc, 0)
        self.assertTrue((bundle / "manifest.json").exists())
        self.assertTrue(list((bundle / "images" / "floorplans").glob("*.png")))

        # the same, selected by a links CSV (a link that was never scraped is reported, not fatal)
        shutil.rmtree(bundle)
        links = self.tmp / "batch.csv"
        links.write_text(f"Links\n{URL}\n{URL2}\n", encoding="utf-8")
        rc = enrich.main(["--csv", str(links), "--out", str(self.tmp / "out"), "--no-description"])
        self.assertEqual(rc, 0)
        self.assertTrue((bundle / "manifest.json").exists())


class CredentialsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config(ROOT / "does-not-exist.toml")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_defaults_point_at_homish_india(self):
        self.assertEqual(self.cfg.gcp["project_id"], "homish-515119")
        self.assertEqual(self.cfg.gcp["credentials_file"], "credentials/homish-515119-sa.json")

    def test_service_account_key_file_is_used(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import rsa

        from homish_enrich.gcp import load_credentials
        pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
        key = self.tmp / "sa.json"
        key.write_text(json.dumps({
            "type": "service_account", "project_id": "homish-515119", "private_key_id": "abc", "private_key": pem,
            "client_email": "homish-pipeline@homish-515119.iam.gserviceaccount.com", "client_id": "1",
            "token_uri": "https://oauth2.googleapis.com/token"}), encoding="utf-8")
        self.cfg.gcp["credentials_file"] = str(key)
        creds, source = load_credentials(self.cfg)
        self.assertEqual(creds.service_account_email, "homish-pipeline@homish-515119.iam.gserviceaccount.com")
        self.assertIn(str(key), source)

    def test_wrong_kind_of_file_is_rejected(self):
        from homish_enrich.gcp import CredentialsError, load_credentials
        key = self.tmp / "user.json"
        key.write_text(json.dumps({"type": "authorized_user"}), encoding="utf-8")
        self.cfg.gcp["credentials_file"] = str(key)
        with self.assertRaises(CredentialsError):
            load_credentials(self.cfg)


if __name__ == "__main__":
    unittest.main()
