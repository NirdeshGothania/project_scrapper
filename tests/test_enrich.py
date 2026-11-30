"""
Offline tests for the enrichment pipeline - no GCP needed (Vertex + GCS are faked).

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
from homish_enrich.config import load_config  # noqa: E402
from homish_enrich.description import DescriptionStage, build_facts, fact_check  # noqa: E402
from homish_enrich.floorplans import FloorPlanStage, build_prompt  # noqa: E402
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
    """mode: 'good' (returns a faithful copy), 'blank' (unusable redraw),
    'source_mismatch' (the drawing itself shows 3 bedrooms - caught by the spec, before any image),
    'vision_mismatch' (spec agrees, but the reviewer sees 3 bedrooms in the original)."""

    def __init__(self, mode="good", description=None):
        self.mode, self.description = mode, description
        self.calls = {"image": 0, "text": 0}
        self.references = None

    def edit_image(self, image_bytes, mime, prompt, aspect, references=None):
        from homish_enrich.gcp import ImageResult
        self.calls["image"] += 1
        self.last_prompt, self.references = prompt, references
        return ImageResult(blank_plan() if self.mode == "blank" else image_bytes, "gemini-2.5-flash-image")

    def generate_json(self, contents, schema, system=None, temperature=0.2):
        self.calls["text"] += 1
        if schema.__name__ == "DescriptionOut":
            return self.description
        if schema.__name__ == "PlanSpec":
            return dict(SPEC, bedrooms=3) if self.mode == "source_mismatch" else copy.deepcopy(SPEC)
        good = self.mode == "good"
        return {"same_layout": good, "room_count_original": 5, "room_count_new": 5 if self.mode != "blank" else 0,
                "bedrooms_original": 3 if self.mode == "vision_mismatch" else 2,
                "bedrooms_new": 2 if self.mode != "blank" else 0,
                "toilets_original": 1, "toilets_new": 1 if self.mode != "blank" else 0,
                "extras_found": [], "missing_or_changed": [] if self.mode != "blank" else ["everything"],
                "has_foreign_branding": False, "has_added_text": False,
                "verdict": "pass" if good else "fail"}


class FakeUploader:
    def __init__(self):
        self.objects = {}

    def upload(self, data, name, content_type="image/png"):
        self.objects[name] = data
        return f"https://storage.googleapis.com/homish-media/{name}"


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
        dumped = json.dumps(ctx) + build_prompt(ctx) + " ".join(strip_lines(ctx))
        self.assertNotIn("2.55", dumped)
        self.assertEqual(file_slug(ctx), "2bhk-1t-1165sqft-type9")
        self.assertIn("exactly 2 bedrooms, 1 toilets", build_prompt(ctx))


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


class FloorPlanPipelineTest(unittest.TestCase):
    """The Vertex (Gemini) engine. enrich.config.toml now defaults to the cv engine, so these pin the
    engine and the settings the vertex flow was built with."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config()
        self.cfg.floorplans.update(engine="vertex", prompt_version="fp-v2", concurrency=1,
                                   keep_published_prompt_versions=["fp-v1"],
                                   keep_published_models=["gemini-3-pro-image", "gemini-3.1-flash-image"])
        self.src = synthetic_plan()
        self._orig_download = fp_mod.download
        fp_mod.download = lambda url, retries=3: self.src

    def tearDown(self):
        fp_mod.download = self._orig_download
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_stage(self, vertex, **kw):
        rec = copy.deepcopy(RECORD)
        up = FakeUploader()
        man = Manifest(self.tmp / "enrich_manifest.json")
        summary = FloorPlanStage(self.cfg, rec, self.tmp, man, vertex=vertex, uploader=up, **kw).run()
        return rec, summary, up

    def test_good_redraw_is_published_and_cached(self):
        v = FakeVertex("good")
        rec, s, up = self.run_stage(v)
        img = rec["floor_plans"]["plans"][0]["images_2d"][0]
        self.assertEqual(s["published"], 1, s)
        self.assertEqual(img["homish"]["status"], "published")
        self.assertTrue(img["homish"]["url"].startswith("https://storage.googleapis.com/homish-media/projects/4172/floorplans/2bhk-1t-1165sqft-type9_"))
        self.assertEqual(rec["floor_plans"]["plans"][0]["unit_spec"]["toilets"], 1)
        self.assertEqual(len(up.objects), 1)
        self.assertEqual(img["url"], "https://example.invalid/a.jpg")          # source kept for provenance
        # second run: zero model calls
        self.assertEqual(v.calls, {"image": 1, "text": 2})                    # spec + vision review
        self.assertTrue(list((self.tmp / "floorplans_homish" / "raw").glob("*.jpg")))   # raw output kept
        # second run: zero model calls, and the original is read from the local cache (no download)
        fp_mod.download = lambda url, retries=3: (_ for _ in ()).throw(AssertionError("downloaded again"))
        v2 = FakeVertex("good")
        _, s2, _ = self.run_stage(v2)
        self.assertEqual(v2.calls, {"image": 0, "text": 0})
        self.assertEqual(s2["cached"], 1)

    def test_prompt_has_style_reference_and_room_checklist(self):
        v = FakeVertex("good")
        self.run_stage(v)
        self.assertEqual(len(v.references), 2)                                # example original + Homish redraw
        self.assertIn("EXAMPLE HOMISH REDRAW", v.references[1][0])
        self.assertIn("ROOM CHECKLIST", v.last_prompt)
        self.assertIn("BED RM-2  —  11'6\"X14'0\"", v.last_prompt)
        self.assertIn("exactly 2 bedrooms, 1 toilets", v.last_prompt)
        self.cfg.floorplans["style_reference"] = False
        v2 = FakeVertex("good")
        self.run_stage(v2, force=True)
        self.assertEqual(v2.references, [])
        self.assertNotIn("EXAMPLE", v2.last_prompt)

    def test_published_image_from_older_version_and_model_is_kept(self):
        v = FakeVertex("good")
        self.run_stage(v)
        man = Manifest(self.tmp / "enrich_manifest.json")
        key = next(k for k in man.entries if k.startswith("fp:"))
        man.entries[key].update(prompt_version="fp-v1", model="gemini-3-pro-image")
        man.put(key, man.entries[key])
        v2 = FakeVertex("good")
        rec, s, _ = self.run_stage(v2)
        self.assertEqual(v2.calls["image"], 0)
        self.assertEqual(rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]["model"], "gemini-3-pro-image")
        # ...but an old needs_review entry is retried with the current pipeline
        man = Manifest(self.tmp / "enrich_manifest.json")
        man.entries[key].update(status="needs_review")
        man.put(key, man.entries[key])
        v3 = FakeVertex("good")
        _, s3, _ = self.run_stage(v3)
        self.assertEqual(v3.calls["image"], 1)
        self.assertEqual(s3["published"], 1)

    def test_bad_redraw_goes_to_review_never_published(self):
        v = FakeVertex("blank")
        rec, s, up = self.run_stage(v)
        img = rec["floor_plans"]["plans"][0]["images_2d"][0]
        self.assertEqual(img["homish"]["status"], "needs_review")
        self.assertIsNone(img["homish"]["url"])
        self.assertEqual(up.objects, {})
        self.assertEqual(v.calls["image"], self.cfg.floorplans["max_attempts"])
        review = list((self.tmp / "review").glob("*/qa.json"))
        self.assertEqual(len(review), 1)
        self.assertIn("REJECTED", v.last_prompt)                              # feedback fed into the retry

    def test_source_details_mismatch_caught_before_any_image_call(self):
        v = FakeVertex("source_mismatch")
        rec, _, up = self.run_stage(v)
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual(h["status"], "needs_review")
        self.assertEqual(h["reasons"][0], "source_details_mismatch")
        self.assertIn("original shows 3 bedrooms", h["reasons"][1])
        self.assertEqual(v.calls["image"], 0)                                 # nothing paid for
        self.assertEqual(up.objects, {})
        self.assertTrue(list((self.tmp / "review").glob("*/qa.json")))

    def test_vision_mismatch_stops_after_one_attempt(self):
        v = FakeVertex("vision_mismatch")
        rec, _, _ = self.run_stage(v)
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual(h["reasons"][0], "source_details_mismatch")
        self.assertEqual(v.calls["image"], 1)

    def test_billing_403_stops_run_without_retries_and_is_not_cached(self):
        from homish_enrich.gcp import AccessError, with_retries

        class Denied(Exception):
            __module__ = "google.genai.errors"
            code = 403
        tries = []

        def call():
            tries.append(1)
            raise Denied("Access requires an eligible paid billing account in a supported region")
        with self.assertRaises(AccessError) as cm:
            with_retries(call, "image generation")
        self.assertEqual(len(tries), 1)                                       # 403 is never retried
        self.assertIn("Upgrade", str(cm.exception))

        class DeniedVertex(FakeVertex):
            def edit_image(self, *a, **k):
                self.calls["image"] += 1
                raise cm.exception
        rec, s, up = self.run_stage(DeniedVertex())
        self.assertIn("billing", s["stopped"])
        self.assertEqual(rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]["status"], "error")
        _, s2, _ = self.run_stage(FakeVertex("good"))                         # next run retries it
        self.assertEqual(s2["published"], 1, s2)


class CvFloorPlanStageTest(unittest.TestCase):
    """[floorplans] engine = "cv": the OpenCV engine inside the real stage (no Vertex client at all)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_cv import synthetic_prestige_plan
        cls.plan_src, _ = synthetic_prestige_plan()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config()
        self.cfg.floorplans.update(engine="cv", prompt_version="fp-cv4", concurrency=1)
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
        up = FakeUploader()
        summary = FloorPlanStage(self.cfg, rec, self.tmp, Manifest(self.tmp / "enrich_manifest.json"),
                                 vertex=None, uploader=up, **kw).run()
        return rec, summary, up

    def test_published_with_svg_and_cached_without_any_model(self):
        rec, s, up = self.run_stage()
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual(s["published"], 1, h["reasons"])
        self.assertEqual(h["model"], "cv-1")
        self.assertTrue(h["url"].endswith(".png"))
        self.assertTrue(h["svg_url"].endswith(".svg"))
        self.assertEqual(sorted(n.rsplit(".", 1)[1] for n in up.objects), ["png", "svg"])
        svg = up.objects[next(n for n in up.objects if n.endswith(".svg"))]
        self.assertIn(b"<svg", svg)
        self.assertIn(b'id="watermark"', svg)                               # same strip + mark as the PNG
        self.assertIn("Prestige Shantiniketan".encode(), svg)
        self.assertEqual((h["qa"]["bedrooms"], h["qa"]["toilets"]), (2, 1))
        # room schedule (area from each written dimension) and the CAD drawing kept locally
        self.assertTrue(any(r["area_source"] == "dimension" and r["area_sqft"] for r in h["rooms"]))
        self.assertTrue(list((self.tmp / "floorplans_homish" / "dxf").glob("*.dxf")))
        self.assertTrue(list((self.tmp / "floorplans_homish" / "svg").glob("*.svg")))
        # rerun: cached, nothing redrawn or uploaded
        _, s2, up2 = self.run_stage()
        self.assertEqual((s2["cached"], up2.objects), (1, {}))

    def test_listing_mismatch_goes_to_review_with_editable_scene(self):
        rec, s, up = self.run_stage(self.record(bedrooms=3))
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual(h["status"], "needs_review")
        self.assertEqual(h["reasons"][0], "source_details_mismatch")
        self.assertEqual(up.objects, {})
        review = next((self.tmp / "review").iterdir())
        for name in ("scene.json", "render.png", "render.svg", "plan.png", "plan.svg", "plan.dxf", "qa.json",
                     "debug/05_rooms.png", "original.jpg"):
            self.assertTrue((review / name).exists(), name)
        # render.* = what would be published (plan + info strip + watermark); plan.* = the bare redraw
        with Image.open(review / "render.png") as full, Image.open(review / "plan.png") as bare:
            self.assertGreater(full.height, bare.height)
        self.assertIn('id="watermark"', (review / "render.svg").read_text(encoding="utf-8"))

    def test_unreadable_plan_goes_to_review_never_published(self):
        self.src = blank_plan()
        rec, s, up = self.run_stage()
        self.assertEqual(rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]["status"], "needs_review")
        self.assertEqual(up.objects, {})

    def test_rerender_publishes_a_scene_a_person_fixed(self):
        rec, s, _ = self.run_stage(self.record(bedrooms=3))           # listing says 3: review
        self.assertEqual(s["needs_review"], 1)
        review = next((self.tmp / "review").iterdir())
        scene = json.loads((review / "scene.json").read_text(encoding="utf-8"))
        # the reviewer decides the drawing is right and the listing wrong is NOT for the engine to fix;
        # here they correct the listing instead and sign the scene off
        scene["reviewed"] = True
        (review / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
        rec2 = self.record(bedrooms=2)
        up = FakeUploader()
        out = FloorPlanStage(self.cfg, rec2, self.tmp, Manifest(self.tmp / "enrich_manifest.json"),
                             uploader=up).rerender()
        h = rec2["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertEqual((out["published"], h["status"]), (1, "published"))
        self.assertEqual(len(up.objects), 2)                            # png + svg

    def test_dry_run_reports_zero_model_calls(self):
        plan = FloorPlanStage(self.cfg, self.record(), self.tmp, Manifest(self.tmp / "m.json")).plan_dry_run()
        self.assertEqual((plan["engine"], plan["to_generate"]), ("cv", 1))
        self.assertEqual(set(plan["estimated_calls"].values()), {0})

    def test_cli_runs_cv_floorplans_without_vertex(self):
        import enrich
        proj = self.tmp / "proj"
        proj.mkdir()
        (proj / "project.json").write_text(json.dumps(self.record()), encoding="utf-8")
        made = []
        import homish_enrich.gcp as gcp
        orig = gcp.VertexClient
        gcp.VertexClient = lambda *a, **k: made.append(1)               # must never be created
        try:
            rc = enrich.main([str(proj / "project.json"), "--only", "floorplans", "--local", "--engine", "cv"])
        finally:
            gcp.VertexClient = orig
        self.assertEqual((rc, made), (0, []))
        out = json.loads((proj / "project.homish.json").read_text(encoding="utf-8"))
        self.assertEqual(out["meta"]["enrichment"]["floorplan_engine"], "cv")
        self.assertNotIn("vertex_calls", out["meta"]["enrichment"])
        self.assertTrue(list((proj / "homish_media").rglob("*.svg")))


class ModelChainTest(unittest.TestCase):
    """VertexClient falls back through [models] image_models without a real Google client."""

    def client(self, behaviour: dict):
        import threading

        from homish_enrich.gcp import RateLimiter, VertexClient
        vc = VertexClient.__new__(VertexClient)
        vc.cfg, vc.image_models, vc.unavailable = load_config(), list(behaviour), {}
        vc._lock, vc._image_rl, vc._text_rl = threading.Lock(), RateLimiter(0), RateLimiter(0)
        vc.calls = {"image": 0, "text": 0, "image_by_model": {}}
        vc.tried = []

        def fake_edit(model, *a):
            vc.tried.append(model)
            outcome = behaviour[model]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        vc._edit_with = fake_edit
        return vc

    def test_paid_only_model_is_skipped_once_then_fallback_used(self):
        from homish_enrich.gcp import AccessError
        vc = self.client({"gemini-3-pro-image": AccessError("needs an eligible paid billing account", 403),
                          "gemini-2.5-flash-image": b"png"})
        r1 = vc.edit_image(b"x", "image/png", "p", "4:3")
        r2 = vc.edit_image(b"x", "image/png", "p", "4:3")
        self.assertEqual((r1.model, r1.data, r2.model), ("gemini-2.5-flash-image", b"png", "gemini-2.5-flash-image"))
        self.assertEqual(vc.tried, ["gemini-3-pro-image", "gemini-2.5-flash-image", "gemini-2.5-flash-image"])
        self.assertIn("gemini-3-pro-image", vc.unavailable)

    def test_no_usable_model_raises_access_error(self):
        from homish_enrich.gcp import AccessError
        vc = self.client({"a": AccessError("billing", 403), "b": AccessError("not found", 404)})
        with self.assertRaises(AccessError) as cm:
            vc.edit_image(b"x", "image/png", "p", None)
        self.assertIn("no usable image model", str(cm.exception))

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

    def test_legacy_single_image_model_config(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            p = tmp / "c.toml"
            p.write_text('[models]\nimage_model = "gemini-3-pro-image"\n', encoding="utf-8")
            self.assertEqual(load_config(p).models["image_models"], ["gemini-3-pro-image"])
            self.assertEqual(load_config().models["image_models"][0], "gemini-3-pro-image")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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
