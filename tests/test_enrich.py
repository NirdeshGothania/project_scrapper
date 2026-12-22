"""
Offline tests for the enrichment stages - no GCP needed (Vertex is faked; nothing is uploaded anywhere).

    python -m unittest tests.test_enrich -v
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from homish_enrich import floorplans as fp_mod  # noqa: E402
from homish_enrich.bundle import BundleWriter  # noqa: E402
from homish_enrich.config import load_config  # noqa: E402
from homish_enrich.description import DescriptionStage, build_facts, fact_check  # noqa: E402
from homish_enrich.floorplans import FloorPlanStage  # noqa: E402
from homish_enrich.manifest import Manifest  # noqa: E402
from homish_enrich.plan_context import build_plan_context, file_slug, parse_unit_name, strip_lines  # noqa: E402
from homish_enrich.watermark import compose  # noqa: E402


def synthetic_plan(labels=True) -> bytes:
    """A simple plan image with room labels + dimensions that RapidOCR can read."""
    img = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
    except OSError:
        f = ImageFont.load_default()
    rooms = [((30, 30, 330, 290), "BED RM-1", "12'0\"X14'0\""), ((330, 30, 630, 290), "BED RM-2", "11'6\"X14'0\""),
             ((630, 30, 870, 290), "TOILET", "6'0\"X8'0\""), ((30, 290, 450, 570), "LIVING", "12'6\"X21'2\""),
             ((450, 290, 870, 570), "KITCHEN", "9'0\"X11'2\"")]
    for box, name, dim in rooms:
        d.rectangle(box, outline="black", width=6)
        if labels:
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            d.text((cx - 60, cy - 25), name, fill="black", font=f)
            d.text((cx - 60, cy + 5), dim, fill="black", font=f)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def blank_plan() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (900, 600), "white").save(buf, "PNG")
    return buf.getvalue()


RECORD = {
    "meta": {"project_id": "4172"},
    "hero": {"project_name": "Prestige Shantiniketan", "builder": "Prestige Group", "locality": "Whitefield",
             "city": "Bangalore East", "address": "Whitefield, Bangalore", "construction_status": "Ready to move",
             "possession": "Ready since Nov, 2011", "key_highlights": ["105-acre township with World Trade Center"],
             "price_range": {"label": "2.55 - 5.93 Cr", "note": "+ Charges"}},
    "overview": {"total_units": 3002, "towers": 24, "floors": 19, "project_area": "105 acres", "open_area_pct": 75,
                 "description": "Prestige Shantiniketan in Whitefield, Bangalore is a ready-to-move housing society.",
                 "configurations": [{"label": "2 BHK", "property_type": "Apartment", "area_label": "1,165 - 1,359 sqft",
                                     "area_type": "Super Built-up Area", "price_label": "2.55 - 2.97 Cr"}]},
    "location": {"nearby": [{"category": "Mall", "name": "Forum Shantiniketan Mall", "distance": "100 mtrs", "distance_km": 0.1}]},
    "amenities": {"groups": [{"category": "Sports", "items": [{"name": "Swimming Pool", "premium": True}]}]},
    "community": {"overall_rating": 4.5, "total_reviews": 114, "positive_tags": {"Shops within Society": 49}},
    "floor_plans": {"plans": [{
        "id": "planA", "config": "2 BHK Apartment", "bhk": "2 BHK", "bedrooms": 2, "property_type": "Apartment",
        "area_type": "Super Built-up Area", "area_sqft": 1165.0, "area_label": "1165 sq.ft.",
        "area_secondary_label": "108.23 sq.m.", "price_label": "2.55 Cr",
        "images_2d": [{"name": "2BHK+1T (9), Super Area : 1165 sqft (108.23 sqm), Apartment",
                       "alt": "x", "url": "https://example.invalid/a.jpg"}]}]},
}


SPEC = {"rooms": [{"label": "BED RM-1", "dimension": "12'0\"X14'0\""}, {"label": "BED RM-2", "dimension": "11'6\"X14'0\""},
                  {"label": "TOILET", "dimension": "6'0\"X8'0\""}, {"label": "LIVING", "dimension": "12'6\"X21'2\""},
                  {"label": "KITCHEN", "dimension": "9'0\"X11'2\""}],
        "bedrooms": 2, "toilets": 1, "extras": [], "has_entrance_marker": False, "has_north_arrow": False,
        "text_to_remove": [], "readable": True}


class FakeVertex:
    """Description model only: Google Cloud is used for nothing else."""

    def __init__(self, description=None):
        self.description = description
        self.calls = {"text": 0}

    def generate_json(self, contents, schema, system=None, temperature=0.2):
        self.calls["text"] += 1
        assert schema.__name__ == "DescriptionOut", schema.__name__
        return self.description


class NameParserTest(unittest.TestCase):
    CASES = [
        ("2BHK+2T (9), Super Area : 1165 sqft (108.23 sqm), Apartment", 2, 2, [], "9", 1165),
        ("2 BHK (14), Super Area : 1297 sqft (120.5 sqm), Apartment", 2, None, [], "14", 1297),
        ("3BHK+4T+Study+Servant Room (12), Super Area : 2171 sqft (201.69 sqm), Apartment", 3, 4,
         ["Study", "Servant Room"], "12", 2171),
        ("4BHK+6T+Servant Room (7), Super Area : 3039 sqft (282.33 sqm), Apartment", 4, 6, ["Servant Room"], "7", 3039),
        ("4BHK (16), Super Area : 2912 sqft (270.53 sqm), Apartment", 4, None, [], "16", 2912),
        ("3BHK+3T+Pooja (2), Carpet Area : 1,450 sqft, Apartment", 3, 3, ["Pooja Room"], "2", 1450),
    ]

    def test_cases(self):
        for name, beds, toilets, extras, variant, area in self.CASES:
            s = parse_unit_name(name)
            self.assertEqual((s["bedrooms"], s["toilets"], s["extras"], s["variant"], s["area_sqft"]),
                             (beds, toilets, extras, variant, area), name)

    def test_all_scraped_names_parse(self):
        p = ROOT / "output/prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172/project.json"
        if not p.exists():
            self.skipTest("no scraped project.json")
        rec = json.loads(p.read_text(encoding="utf-8"))
        for plan in rec["floor_plans"]["plans"]:
            for img in plan["images_2d"]:
                ctx = build_plan_context(plan, img, rec)
                self.assertEqual(ctx["bedrooms"], plan["bedrooms"], img["name"])
                self.assertEqual(ctx["warnings"], [], img["name"])

    def test_context_has_no_price_or_sellers(self):
        plan = RECORD["floor_plans"]["plans"][0]
        ctx = build_plan_context(plan, plan["images_2d"][0], RECORD)
        dumped = json.dumps(ctx) + " ".join(strip_lines(ctx))
        self.assertNotIn("2.55", dumped)
        self.assertEqual(file_slug(ctx), "2bhk-1t-1165sqft-type9")


class WatermarkTest(unittest.TestCase):
    def test_deterministic_and_strip_added(self):
        cfg = load_config()
        src = synthetic_plan()
        a, w, h = compose(src, ["2 BHK · 1 Toilet", "1,165 sq.ft", "Prestige Shantiniketan"], cfg)
        b, _, _ = compose(src, ["2 BHK · 1 Toilet", "1,165 sq.ft", "Prestige Shantiniketan"], cfg)
        self.assertEqual(hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest())
        self.assertEqual(w, 1200)                        # 900 px input upscaled to min_long_edge
        self.assertGreater(h, 800)                       # info strip appended
        cfg.floorplans["info_strip"] = False
        _, w2, h2 = compose(src, ["x"], cfg)
        self.assertEqual((w2, h2), (1200, 800))
        cfg.floorplans["min_long_edge"] = 0
        self.assertEqual(compose(src, ["x"], cfg)[1:], (900, 600))


class CvFloorPlanStageTest(unittest.TestCase):
    """The OpenCV engine inside the real stage: redraws go straight into the bundle, never to a review folder."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_cv import synthetic_prestige_plan
        cls.plan_src, _ = synthetic_prestige_plan()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config()
        self.cfg.floorplans.update(prompt_version="fp-cv4", concurrency=1)
        self.cfg["floorplans_3d"]["enabled"] = False             # 2D behaviour here; 3D: tests/test_cv3d.py
        self.src = self.plan_src
        self._orig_download = fp_mod.download
        fp_mod.download = lambda url, retries=3: self.src

    def tearDown(self):
        fp_mod.download = self._orig_download
        shutil.rmtree(self.tmp, ignore_errors=True)

    def record(self, bedrooms=2, toilets=1):
        rec = copy.deepcopy(RECORD)
        p = rec["floor_plans"]["plans"][0]
        p["bedrooms"] = bedrooms
        p["images_2d"][0]["name"] = f"{bedrooms}BHK+{toilets}T (9), Super Area : 1165 sqft (108.23 sqm), Apartment"
        return rec

    def run_stage(self, rec=None, **kw):
        rec = rec or self.record()
        writer = BundleWriter(self.tmp / "bundle")
        summary = FloorPlanStage(self.cfg, rec, self.tmp / "work", Manifest(self.tmp / "work" / "enrich_manifest.json"),
                                 writer=writer, **kw).run()
        return rec, summary, writer

    def bundle_files(self):
        root = self.tmp / "bundle"
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) if root.exists() else []

    def test_published_into_the_bundle_and_cached(self):
        rec, s, writer = self.run_stage()
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual(s["published"], 1, h["reasons"])
        self.assertEqual(h["engine"], "cv-1")
        self.assertTrue(h["ref"].startswith("bundle:images/floorplans/2bhk-1t-1165sqft-type9_"), h["ref"])
        self.assertTrue(h["ref"].endswith(".png"))
        self.assertTrue(writer.exists(h["ref"]))
        self.assertEqual(self.bundle_files(), [h["ref"][len("bundle:"):]])         # PNG only: no SVG / DXF / original
        with Image.open(writer.path(h["ref"])) as im:
            self.assertEqual((im.width, im.height), (h["width"], h["height"]))
        self.assertEqual((h["qa"]["bedrooms"], h["qa"]["toilets"]), (2, 1))
        self.assertTrue(any(r["area_source"] == "dimension" and r["area_sqft"] for r in h["rooms"]))
        # bare redraw + CAD drawing stay in work/, not in the bundle
        self.assertTrue(list((self.tmp / "work" / "floorplans" / "dxf").glob("*.dxf")))
        self.assertTrue(list((self.tmp / "work" / "floorplans" / "raw").glob("*.png")))
        self.assertFalse((self.tmp / "work" / "review").exists())
        self.assertFalse((self.tmp / "review").exists())
        # rerun: cached, original read from work/raw (no download)
        fp_mod.download = lambda url, retries=3: (_ for _ in ()).throw(AssertionError("downloaded again"))
        _, s2, _ = self.run_stage()
        self.assertEqual(s2["cached"], 1)

    def test_missing_bundle_file_is_redrawn(self):
        rec, _, writer = self.run_stage()
        writer.path(rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]["ref"]).unlink()
        _, s2, _ = self.run_stage()
        self.assertEqual((s2["cached"], s2["published"]), (0, 1))
        self.assertEqual(len(self.bundle_files()), 1)

    def test_listing_mismatch_is_bundled_flagged_needs_check(self):
        rec, s, writer = self.run_stage(self.record(bedrooms=3))
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual((s["needs_check"], h["status"]), (1, "needs_check"))
        self.assertEqual(h["reasons"][0], "source_details_mismatch")
        self.assertTrue(writer.exists(h["ref"]))                                # admin previews it on Homish
        self.assertFalse((self.tmp / "review").exists())
        self.assertFalse((self.tmp / "work" / "review").exists())
        # needs_check is cached too, until --retry-checks
        _, s2, _ = self.run_stage(self.record(bedrooms=3))
        self.assertEqual(s2["cached"], 1)
        _, s3, _ = self.run_stage(self.record(bedrooms=3), retry_checks=True)
        self.assertEqual(s3["cached"], 0)

    def test_unreadable_plan_never_bundled(self):
        self.src = blank_plan()
        rec, s, _ = self.run_stage()
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual((s["unusable"], h["status"], h["ref"]), (1, "unusable", None))
        self.assertEqual(self.bundle_files(), [])

    def test_download_error_is_reported_not_raised(self):
        fp_mod.download = lambda url, retries=3: (_ for _ in ()).throw(RuntimeError("HTTP 404"))
        rec, s, _ = self.run_stage()
        self.assertEqual(s["error"], 1)
        self.assertEqual(rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]["status"], "error")

    def test_debug_overlays_go_to_work_only(self):
        self.cfg.cv["debug"] = True
        self.run_stage(self.record(bedrooms=3))
        dbg = next((self.tmp / "work" / "debug").iterdir())
        for name in ("scene.json", "plan.png", "qa.json"):
            self.assertTrue((dbg / name).exists(), name)
        self.assertEqual(len(self.bundle_files()), 1)

    def test_dry_run_reports_no_api_calls(self):
        plan = FloorPlanStage(self.cfg, self.record(), self.tmp, Manifest(self.tmp / "m.json"),
                              writer=BundleWriter(self.tmp / "bundle")).plan_dry_run()
        self.assertEqual((plan["engine"], plan["to_generate"]), ("cv-1", 1))


class RateLimiterTest(unittest.TestCase):
    def test_rate_limiter_spaces_calls(self):
        import time

        from homish_enrich.gcp import RateLimiter
        rl = RateLimiter(600)                                   # one call per 0.1 s
        t = time.monotonic()
        for _ in range(4):
            rl.wait()
        self.assertGreaterEqual(time.monotonic() - t, 0.28)
        self.assertEqual(RateLimiter(0).wait(), 0.0)


class QaAndConfigTest(unittest.TestCase):
    def test_spec_prevents_false_new_dimension_failures(self):
        """The 3 BHK Type D2 case: OCR of the blurry original missed dimensions the redraw shows."""
        from collections import Counter

        from homish_enrich.qa import text_check
        cfg = load_config()
        orig = {"dims": Counter({"120X140": 1, "60X80": 1, "90X112": 1}), "labels": Counter({"BED": 2}), "branding": []}
        new = {"dims": Counter({"120X140": 1, "60X80": 1, "115X140": 1, "126X212": 1, "90X112": 1, "50X33": 1}),
               "labels": Counter({"BED": 2}), "branding": []}
        self.assertFalse(text_check(orig, new, cfg)["pass"])               # old behaviour: false failure
        spec = {"rooms": [{"label": n, "dimension": d} for n, d in [
            ("BED RM-1", "11'6\"X14'0\""), ("MASTER", "12'0\"X14'0\""), ("TOILET", "6'0\"X8'0\""),
            ("LIVING", "12'6\" x 21'2\""), ("KITCHEN", "9'0\"X11'2\""), ("TOI.", "5'0\"X3'3\"")]]}
        r = text_check(orig, new, cfg, spec)
        self.assertTrue(r["pass"], r["reasons"])
        self.assertEqual(r["dims_reference"], "spec")
        # a genuinely changed dimension (5'0" -> 5'6") is still caught
        bad = dict(new, dims=new["dims"] - Counter({"50X33": 1}) + Counter({"56X33": 1, "80X30": 1}))
        self.assertFalse(text_check(orig, bad, cfg, spec)["pass"])

    def test_precheck(self):
        from homish_enrich.spec import precheck
        ctx = {"bedrooms": 2, "toilets": 2}
        self.assertEqual(precheck(dict(SPEC, toilets=2), ctx), [])
        self.assertTrue(precheck(dict(SPEC, toilets=2, bedrooms=3), ctx))
        self.assertEqual(precheck(dict(SPEC, bedrooms=3, readable=False), ctx), [])
        self.assertEqual(precheck(None, ctx), [])

    def test_config_has_no_storage_or_image_models(self):
        cfg = load_config()
        self.assertNotIn("bucket", cfg.gcp)
        self.assertEqual(set(cfg.models), {"text_model"})

    def test_style_reference_round_trip(self):
        """tools/make_style_reference.py recovers the clean redraw from a published image."""
        sys.path.insert(0, str(ROOT / "tools"))
        from make_style_reference import unwatermark
        cfg = load_config()
        src = Image.open(io.BytesIO(synthetic_plan())).convert("RGB").resize((1200, 800))
        buf = io.BytesIO(); src.save(buf, "PNG")
        published, _, _ = compose(buf.getvalue(), ["2 BHK · 1 Toilet", "1,165 sq.ft", "Prestige"], cfg)
        back = unwatermark(published, 3, cfg)
        self.assertEqual(back.size, src.size)
        import numpy as np
        diff = np.abs(np.asarray(back, dtype=int) - np.asarray(src, dtype=int)).max()
        self.assertLessEqual(diff, 3)


GOOD_DESC = {
    "description": ("Prestige Shantiniketan by Prestige Group is a ready-to-move residential community in Whitefield, "
                    "Bangalore. Spread across 105 acres, it has 3,002 homes in 24 towers of up to 19 floors, with 75% "
                    "of the land kept as open space. Homes are offered as 2 BHK apartments with super built-up areas "
                    "of 1,165 - 1,359 sqft. Residents rate the society 4.5 out of 5 across 114 reviews and often "
                    "mention the shops within the society. The Forum Shantiniketan Mall is about 100 mtrs away, so "
                    "daily shopping, dining and entertainment are within walking distance. A swimming pool is among "
                    "the facilities on site. The township also includes a World Trade Center, which brings offices "
                    "close to home and makes the everyday commute shorter for many working residents. With possession "
                    "already given and a mature, well-kept campus, it suits families who want to move in without "
                    "waiting for construction to finish, in one of the most established parts of east Bangalore."),
    "short_description": "Ready-to-move 105-acre township in Whitefield with 3,002 homes by Prestige Group.",
    "highlights": ["105-acre township", "75% open space", "Rated 4.5 by residents"],
}


class DescriptionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.facts = build_facts(RECORD)

    def test_good_text_passes(self):
        self.assertEqual(fact_check(GOOD_DESC, self.facts, self.cfg), [])

    def test_invented_number_and_portal_rejected(self):
        bad = dict(GOOD_DESC, description=GOOD_DESC["description"] + " It has 7 clubhouses, see 99acres.")
        problems = fact_check(bad, self.facts, self.cfg)
        self.assertTrue(any("numbers not in FACTS: 7" in p for p in problems), problems)
        self.assertTrue(any("banned" in p for p in problems), problems)

    def test_stage_replaces_and_keeps_original(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            rec = copy.deepcopy(RECORD)
            res = DescriptionStage(self.cfg, rec, Manifest(tmp / "m.json"), vertex=FakeVertex(description=GOOD_DESC)).run()
            self.assertEqual(res["status"], "published")
            self.assertEqual(rec["overview"]["description"], GOOD_DESC["description"])
            self.assertIn("ready-to-move housing society", rec["overview"]["description_source"]["text"])
            self.assertEqual(rec["overview"]["description_meta"]["fact_check"], "pass")
            # bad output -> original kept
            rec2 = copy.deepcopy(RECORD)
            bad = dict(GOOD_DESC, description="Too short with 99 rooms.")
            res2 = DescriptionStage(self.cfg, rec2, Manifest(tmp / "m2.json"), vertex=FakeVertex(description=bad)).run()
            self.assertEqual(res2["status"], "needs_review")
            self.assertEqual(rec2["overview"]["description"], RECORD["overview"]["description"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
