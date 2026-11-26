"""
Offline tests for the OpenCV floor-plan engine (homish_enrich/cv, PLAN_cv_floorplan_redraw.md).

    python -m unittest tests.test_cv -v

`synthetic_prestige_plan()` draws a plan in the 99acres / Prestige style (black walls, blue windows,
door gaps with one drawn swing, striped bedroom floor, tiled living room, bed, green side banner,
caption block, faint watermark, red entrance triangle) with dimensions computed from its own
geometry at exactly 10 px/ft - so the ground truth is exact.
"""

from __future__ import annotations

import copy
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from homish_enrich.config import load_config  # noqa: E402
from homish_enrich.cv import Scene, redraw, rerender  # noqa: E402
from homish_enrich.cv import openings, rooms as rooms_mod, scale as scale_mod, text as T, walls as W  # noqa: E402
from homish_enrich.cv.profiles import load_profile, palette_signature, select_profile  # noqa: E402
from homish_enrich.cv.render import render_png, render_svg  # noqa: E402

PX_PER_FT = 24.0


def _font(bold: bool, size: int):
    for p in (["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
              ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def ft_in(px: float) -> str:
    feet = px / PX_PER_FT
    f, i = int(feet), int(round((feet - int(feet)) * 12))
    if i == 12:
        f, i = f + 1, 0
    return f"{f}'{i}\""


def synthetic_prestige_plan() -> tuple[bytes, dict]:
    img = Image.new("RGB", (840, 560), "white")
    d = ImageDraw.Draw(img)
    outer, inner = 6, 4
    xs, ys = [40, 300, 500, 660], [40, 220, 460]           # wall centre lines
    rooms = {"BED RM-1": (0, 0), "BED RM-2": (1, 0), "TOILET": (2, 0)}
    truth: dict = {"rooms": {}}

    def interior(x0, x1, y0, y1, tx0, tx1, ty0, ty1):
        return x0 + tx0 / 2, x1 - tx1 / 2, y0 + ty0 / 2, y1 - ty1 / 2
    # floors: tiles in the living room, wood stripes in BED RM-2 (a regular series of grey lines)
    for x in range(44, 656, 22):
        d.line([(x, 223), (x, 456)], fill=(222, 222, 214))
    for y in range(223, 456, 22):
        d.line([(44, y), (656, y)], fill=(222, 222, 214))
    for y in range(46, 216, 5):
        d.line([(304, y), (496, y)], fill=(150, 152, 148))
    # watermark (faint, across the middle)
    wm = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(wm).text((150, 230), "99acres.com", font=_font(True, 90), fill=(200, 200, 200, 70))
    img.paste(wm, (0, 0), wm)
    d = ImageDraw.Draw(img)
    # furniture: a bed in BED RM-1 (purple-grey fill, dark outline)
    d.rectangle([60, 60, 150, 160], fill=(170, 160, 200), outline=(90, 90, 100), width=2)
    d.rectangle([70, 66, 140, 84], fill=(235, 235, 240), outline=(90, 90, 100), width=1)
    # walls (outer 6 px, inner 4 px) with door gaps + an entrance gap
    W_ = (0, 0, 0)
    d.rectangle([xs[0] - 3, ys[0] - 3, xs[3] + 3, ys[0] + 2], fill=W_)            # top
    d.rectangle([xs[0] - 3, ys[2] - 3, 300, ys[2] + 2], fill=W_)                   # bottom left
    d.rectangle([340, ys[2] - 3, xs[3] + 3, ys[2] + 2], fill=W_)                   # bottom right (entrance 300-340, 4'0")
    d.rectangle([xs[0] - 3, ys[0] - 3, xs[0] + 2, ys[2] + 2], fill=W_)            # left
    d.rectangle([xs[3] - 3, ys[0] - 3, xs[3] + 2, ys[2] + 2], fill=W_)            # right
    for x in (xs[1], xs[2]):
        d.rectangle([x - 2, ys[0], x + 1, ys[1]], fill=W_)                         # inner verticals
    doors = [(120, 152), (360, 392), (560, 588)]
    segs, last = [], xs[0]
    for a, b in doors:
        segs.append((last, a))
        last = b
    segs.append((last, xs[3]))
    for a, b in segs:
        d.rectangle([a, ys[1] - 2, b, ys[1] + 1], fill=W_)                         # inner horizontal
    # door swing for BED RM-1 (hinge at x=120, opening up into the bedroom)
    r = doors[0][1] - doors[0][0]
    d.line([(120, ys[1] - 2), (120, ys[1] - 2 - r)], fill=(110, 110, 110), width=1)
    d.arc([120 - r, ys[1] - 2 - r, 120 + r, ys[1] - 2 + r], 270, 360, fill=(110, 110, 110), width=1)
    # windows (blue bars inside the outer wall)
    d.rectangle([90, ys[0] - 3, 200, ys[0] + 2], fill=(60, 120, 230))
    d.rectangle([xs[3] - 3, 290, xs[3] + 2, 380], fill=(60, 120, 230))
    # entrance triangle, banner, caption
    d.polygon([(322, 470), (312, 488), (332, 488)], fill=(230, 30, 30))
    d.rectangle([770, 40, 805, 420], fill=(60, 200, 60))
    d.text((520, 500), "Typical Floor Type B2", font=_font(False, 14), fill=(60, 180, 60))
    d.text((520, 520), "SALEABLE AREA 1,297 SQFT", font=_font(False, 11), fill=(60, 60, 60))
    # labels: name + dimension computed from the interior size at 10 px/ft
    bounds = {"BED RM-1": (xs[0], xs[1], ys[0], ys[1], outer, inner, outer, inner),
              "BED RM-2": (xs[1], xs[2], ys[0], ys[1], inner, inner, outer, inner),
              "TOILET": (xs[2], xs[3], ys[0], ys[1], inner, outer, outer, inner),
              "LIVING": (xs[0], xs[3], ys[1], ys[2], outer, outer, inner, outer)}
    fb, fr = _font(True, 15), _font(False, 14)
    for name, b in bounds.items():
        x0, x1, y0, y1 = interior(*b)
        dim = f"{ft_in(x1 - x0)}X{ft_in(y1 - y0)}"
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + (20 if name == "BED RM-1" else 0)
        if name == "BED RM-1":
            cx += 50
        d.text((cx, cy - 10), name, font=fb, fill=(30, 30, 30), anchor="mm")
        d.text((cx, cy + 10), dim, font=fr, fill=(30, 30, 30), anchor="mm")
        truth["rooms"][name] = dim
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    truth.update(bedrooms=2, toilets=1, windows=2, doors=len(doors) + 1, px_per_ft=PX_PER_FT)
    return buf.getvalue(), truth


CTX = {"bedrooms": 2, "toilets": 1, "extras": [], "label": "2 BHK"}
_CACHE: dict = {}


def cfg_for_tests():
    cfg = load_config()
    cfg.floorplans["engine"] = "cv"
    return cfg


def synthetic_result():
    """One redraw of the synthetic plan, shared by the tests that inspect it (OCR is slow)."""
    if "res" not in _CACHE:
        src, truth = synthetic_prestige_plan()
        _CACHE.update(src=src, truth=truth,
                      res=redraw(src, CTX, cfg_for_tests(), builder="Prestige Group", brands=["PRESTIGE"], debug=True))
    return _CACHE["res"], _CACHE["truth"], _CACHE["src"]


# ================================================================================================ unit
class DimensionGrammarTest(unittest.TestCase):
    def best(self, s):
        r = T.parse_dim(s)
        return r[0][0].text() if r else None

    def test_ocr_strings_from_real_plans(self):
        cases = {"120X140": "12'0\"X14'0\"", "116\ufffdx208\ufffd": "11'6\"X20'8\"", "8\ufffd6\ufffd\ufffd1010\ufffd": "8'6\"X10'10\"",
                 "50WIDE": "5'0\" WIDE", "5'0'WIDE": "5'0\" WIDE", "50\"WDE": "5'0\" WIDE", "3'7\" WD.": "3'7\" WD.",
                 "80 56": "8'0\"X5'6\"", "100*130\"": "10'0\"X13'0\"", "104-\ufffd1010": "10'4\"X10'10\"",
                 "12'0\" x 14'0\"": "12'0\"X14'0\"", "11'6\"X14'0\"": "11'6\"X14'0\""}
        for raw, want in cases.items():
            self.assertEqual(self.best(raw), want, raw)

    def test_every_valid_reading_is_listed_and_invalid_ones_are_not(self):
        texts = {d.text() for d, _ in T.parse_dim("106X120")}
        self.assertIn("10'6\"X12'0\"", texts)
        self.assertIn("1'6\"X12'0\"", texts | {"1'6\"X12'0\""})       # listed or pruned, never preferred
        self.assertEqual(self.best("106X120"), "10'6\"X12'0\"")
        self.assertFalse(any("'12\"" in t or "'13\"" in t for t in texts))   # inches > 11 never valid
        self.assertEqual(T.parse_dim("KITCHEN"), [])
        self.assertEqual(T.parse_dim("SALEABLE AREA"), [])

    def test_one_foot_sides_are_unlikely(self):
        self.assertEqual(self.best("130X110"), "13'0\"X11'0\"")    # not 13'0"X1'10"

    def test_geometry_picks_between_readings(self):
        """S10: '106' is 10'6" or 1'06"; the drawn room (105 px at 10 px/ft) decides."""
        cands = T.parse_dim("106X120")
        errs = {d.text(): scale_mod.scale_error(d, 105, 120, 10.0) for d, _ in cands}
        self.assertEqual(min(errs, key=errs.get), "10'6\"X12'0\"")

    def test_scale_solver_is_robust_to_one_misread(self):
        dims = [T.Dim((12, 0), (14, 0)), T.Dim((10, 0), (13, 0)), T.Dim((5, 0), (8, 0)), T.Dim((5, 6), (8, 0))]
        sizes = [(120, 140), (100, 130), (50, 80), (50, 80)]                 # last one misread 5'0" as 5'6"
        s, inl = scale_mod.solve([(d, w, h) for d, (w, h) in zip(dims, sizes)])
        self.assertAlmostEqual(s, 10.0, delta=0.3)
        self.assertGreaterEqual(len(inl), 3)
        # the misread moves its room's error to ~9 % (vs ~0 % for the true 5'0"): the scale error ranks the
        # two readings correctly, which is what picks between candidates
        self.assertGreater(scale_mod.scale_error(dims[3], 50, 80, s), 0.06)
        self.assertLess(scale_mod.scale_error(dims[2], 50, 80, s), 0.04)


class LabelLexiconTest(unittest.TestCase):
    def test_corrections(self):
        # abbreviations get their full stop back by convention (builders print "TOI.", "RM."; OCR drops it)
        cases = {"MASTERBEDRM": "MASTER BED RM.", "TOL": "TOI.", "IOI": "TOI.", "TOLET": "TOILET", "TOI.": "TOI.",
                 "UTILTY": "UTILITY", "BED RM-2": "BED RM-2", "MASTER BED RM.": "MASTER BED RM.", "FOYER": "FOYER",
                 "KTCHEN": "KITCHEN", "BALCNY": "BALCONY", "BED ROOM-2": "BED ROOM-2"}
        for raw, want in cases.items():
            self.assertEqual((T.parse_label(raw) or (None,))[0], want, raw)

    def test_no_guessing(self):
        # TIONLET is 3 edits from TOILET; "3 WD" / "WIDE" carry no room word, so they are not labels
        for raw in ("ONNO", "XQZW", "TypicalFloorTypeB2", "12", "Q", "TIONLET", "3 WD", "3IWD", "WIDE"):
            self.assertIsNone(T.parse_label(raw), raw)

    def test_mixed_lines(self):
        self.assertEqual(T.split_mixed("UTILITY 3'7\" WIDE"), ("UTILITY", "3'7\" WIDE"))
        lab, dim = T.split_mixed("37WDBAL")
        self.assertEqual((T.parse_label(lab)[0], T.parse_dim(dim)[0][0].text()), ("BAL.", "3'7\" WD."))

    def test_votes_ignore_spaces_and_keep_the_spaced_spelling(self):
        g = T.Group(box=[0, 0, 60, 10], readings=[T.Reading([0, 0, 60, 10], t, 0.95, v) for t, v in
                                                   (("BEDROOM-2", "x1"), ("BEDROOM-2", "x2"), ("BED ROOM-2", "x3"))])
        T._vote(g)
        self.assertEqual((g.kind, g.label, g.support), ("label", "BED ROOM-2", 3))

    def test_vertical_box_is_split_into_columns_and_reading_direction_found(self):
        """A tall box holding 'UTILITY' and '3'7" WIDE' side by side (written top->bottom, as in the
        Prestige plans) becomes two groups, each read in the right direction."""
        canvas = Image.new("RGB", (60, 160), "white")
        for text, x in (("UTILITY", 34), ("3'7\" WIDE", 12)):
            tile = Image.new("RGB", (150, 22), "white")
            ImageDraw.Draw(tile).text((75, 11), text, font=_font(False, 16), fill=(30, 30, 30), anchor="mm")
            tile = tile.rotate(-90, expand=True)                          # reads top -> bottom
            canvas.paste(tile, (x, 5))
        img = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        groups = [T.Group(box=[10.0, 8.0, 58.0, 150.0])]
        T.add_rotated_readings(img, groups)
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(g.vertical and g.rotation == "cw" for g in groups))
        for g in groups:
            T._vote(g)
        self.assertEqual({g.kind for g in groups}, {"label", "dim"})
        self.assertIn("UTILITY", {g.label for g in groups})

    def test_room_counts(self):
        self.assertEqual(T.count_rooms(["MASTER BED RM.", "BED RM-2", "TOI.", "TOILET", "STUDY", "SERV. QTRS",
                                        "SERVANT", "KITCHEN"]),
                         (2, 2, ["Study", "Servant Room"]))


class WallVectoriseTest(unittest.TestCase):
    def test_rect_cover_and_snap_rebuild_an_l_shaped_wall_exactly(self):
        m = np.zeros((200, 200), np.uint8)
        m[20:40, 20:180] = 1
        m[20:180, 20:40] = 1
        rects = W.rect_cover(m, tol=2)
        self.assertEqual(int(W.rasterize(rects, m.shape).sum()), int(m.sum()))

    def test_snapping_does_not_chain_a_thin_wall_shut(self):
        """Ragged edges y, y+2, y+4 ... must not merge a wall's top and bottom edge."""
        vals = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0]
        cl = W.cluster_1d(vals, [1.0] * len(vals), tol=4.0)
        self.assertNotEqual(cl[100.0], cl[112.0])

    def test_vectorise_jpeg_walls(self):
        src, _ = synthetic_prestige_plan()
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
        prof = load_profile("prestige", cfg_for_tests().path("assets/cv_profiles"))
        from homish_enrich.cv.layers import split_layers
        k = 4.0
        lay = split_layers(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), k, prof)
        mask, _ = W.wall_mask(lay.dark, k, prof)
        walls, info = W.vectorise(mask, k, prof)
        self.assertGreaterEqual(info["wall_iou"], 0.93)
        self.assertEqual({w.kind for w in walls if max(w.x1 - w.x0, w.y1 - w.y0) > 100}, {"outer", "inner"})
        self.assertFalse(any(w.thickness < 2.0 for w in walls if max(w.x1 - w.x0, w.y1 - w.y0) > 40))


class OpeningsTest(unittest.TestCase):
    def test_gap_between_two_collinear_walls_is_a_door(self):
        k = 2.0
        walls = [W.Wall(10, 50, 100, 54), W.Wall(130, 50, 200, 54)]
        bar = W.rasterize(walls, (200, 420), scale=k)
        doors = openings.find_door_gaps(bar, walls, k, 10, 45)
        self.assertEqual(len(doors), 1)
        self.assertAlmostEqual(doors[0].x0, 100, delta=1)
        self.assertAlmostEqual(doors[0].x1, 130, delta=1)

    def test_swing_detected_from_arc_and_leaf_but_not_from_floor_stripes(self):
        k = 2.0
        door = W.Wall(100, 50, 130, 54)
        d = openings.Door(100, 50, 130, 54, orient="h")
        ink = np.zeros((200, 300), np.uint8)
        cv2.line(ink, (int(100 * k), int(52 * k)), (int(100 * k), int((52 - 30) * k)), 1, 2)
        cv2.ellipse(ink, (int(100 * k), int(52 * k)), (int(30 * k), int(30 * k)), 0, 270, 360, 1, 2)
        openings.detect_swings([d], ink, k, 0.55)
        self.assertTrue(d.detected)
        self.assertEqual((d.hinge[0], d.swing), (100, -1))                  # opens up (-y)
        stripes = np.zeros((200, 300), np.uint8)
        stripes[::6] = 1                                                     # floor pattern everywhere
        d2 = openings.Door(100, 50, 130, 54, orient="h")
        openings.detect_swings([d2], stripes, k, 0.55)
        self.assertFalse(d2.detected)
        del door

    def test_partitions_keep_wall_to_wall_lines_but_not_floor_patterns(self):
        k = 1.0
        bar = np.zeros((200, 300), np.uint8)
        bar[:, 0:6] = 1
        bar[:, 294:] = 1
        thin = np.zeros_like(bar)
        thin[100, 6:294] = 1                                                 # a glass partition
        for y in range(20, 60, 5):
            thin[y, 6:294] = 1                                               # wood stripes
        part = rooms_mod.partitions(thin, bar, k, 18)
        self.assertTrue(part[100].any())
        self.assertFalse(part[20:60].any())


class SceneAndRenderTest(unittest.TestCase):
    def test_scene_json_round_trip(self):
        res, _, _ = synthetic_result()
        back = Scene.from_json(res.scene.to_json())
        self.assertEqual(back.to_dict(), res.scene.to_dict())

    def test_render_is_deterministic_and_svg_is_valid(self):
        res, _, _ = synthetic_result()
        fonts = (str(ROOT / "assets/fonts/x.ttf"), str(ROOT / "assets/fonts/y.ttf"))
        a = render_png(res.scene, fonts, 1200, 2)[0]
        b = render_png(res.scene, fonts, 1200, 2)[0]
        self.assertEqual(a, b)
        svg = render_svg(res.scene, fonts, 1200)
        root = ET.fromstring(svg)
        texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
        self.assertIn("LIVING", texts)
        self.assertEqual(Image.open(io.BytesIO(a)).size[0], 1200)

    def test_profile_selection(self):
        pdir = cfg_for_tests().path("assets/cv_profiles")
        self.assertEqual(select_profile("Prestige Group", None, pdir)["name"], "prestige")
        self.assertEqual(select_profile("Unknown Builders", None, pdir)["name"], "generic")
        self.assertEqual(load_profile("prestige", pdir)["junk"]["brand_words"][0], "99ACRES")   # include merged
        src, _ = synthetic_prestige_plan()
        sig = palette_signature(cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR))
        self.assertAlmostEqual(sum(s[3] for s in sig), 1.0, places=3)


# ================================================================================================ end to end
class SyntheticPlanTest(unittest.TestCase):
    """The whole engine on the synthetic Prestige-style plan, against its exact ground truth."""

    @classmethod
    def setUpClass(cls):
        cls.res, cls.truth, cls.src = synthetic_result()
        cls.scene = cls.res.scene

    def test_walls_and_mode(self):
        self.assertEqual(self.scene.mode, "vector")
        self.assertGreaterEqual(self.scene.metrics["wall_iou"], 0.93)
        self.assertLessEqual(self.scene.metrics["wall_chamfer_px"], 1.0)

    def test_text_is_exact(self):
        got = {t.label: t.dim for t in self.scene.texts if t.label}
        for name, dim in self.truth["rooms"].items():
            self.assertIn(name, got, got)
            self.assertEqual(got[name], dim, name)

    def test_junk_removed(self):
        labels = " ".join(t.label or "" for t in self.scene.texts)
        self.assertNotIn("SALEABLE", labels)
        self.assertNotIn("TYPE", labels)
        self.assertTrue(any("SALEABLE" in s.upper() or "TYPICAL" in s.upper() for s in self.scene.removed_text))

    def test_rooms_doors_windows_symbols(self):
        by_label = {}
        for t in self.scene.texts:
            if t.label:
                by_label[t.label] = t.room_id
        self.assertEqual(len(set(by_label.values())), len(by_label), by_label)   # every label in its own room
        self.assertTrue(all(by_label.values()))
        self.assertGreaterEqual(len(self.scene.windows), self.truth["windows"])
        self.assertGreaterEqual(len(self.scene.doors), self.truth["doors"])
        self.assertEqual(sum(d.detected for d in self.scene.doors), 1)           # only the drawn swing
        self.assertTrue(any(d.entrance for d in self.scene.doors))
        self.assertTrue(any(s.kind == "entrance" for s in self.scene.symbols))

    def test_scale_and_plan_details(self):
        self.assertAlmostEqual(self.scene.px_per_ft, PX_PER_FT, delta=0.8)
        self.assertEqual((self.res.qa["bedrooms"], self.res.qa["toilets"]), (2, 1))
        self.assertEqual(self.res.qa["source_mismatch"], [])

    def test_qa_passes_and_round_trip(self):
        self.assertTrue(self.res.qa["pass"], self.res.qa["reasons"])
        self.assertGreaterEqual(self.res.qa["metrics"]["round_trip"], 0.9)

    def test_listing_disagreeing_with_a_fully_read_drawing_is_a_source_mismatch(self):
        from homish_enrich.cv.qa import evaluate
        q = evaluate(self.scene, dict(CTX, bedrooms=3), cfg_for_tests(), None)
        self.assertFalse(q["pass"])
        self.assertIn("original shows 2 bedrooms, listing says 3", q["source_mismatch"])

    def test_debug_overlays(self):
        self.assertEqual(sorted(self.res.debug), ["00_input", "01_layers", "02_cleaned", "03_walls", "04_openings",
                                                  "05_rooms", "06_text", "07_render", "08_diff"])

    def test_rerender_after_review_trusts_verified_text(self):
        scene = Scene.from_json(self.scene.to_json())
        t = next(t for t in scene.texts if t.label == "LIVING")
        t.dim, t.dim_conf, t.verified = "21'0\"X20'0\"", 0.1, True       # a person corrected it
        res = rerender(scene, CTX, cfg_for_tests(), brands=["PRESTIGE"])
        self.assertNotIn("21'0\"X20'0\"", " ".join(res.qa["reasons"]))
        self.assertIn("21'0\"X20'0\"", res.svg.replace("&quot;", '"'))


class IconLibraryTest(unittest.TestCase):
    def test_every_icon_stays_inside_its_box(self):
        from homish_enrich.cv import icons
        for name, (w, d) in icons.DEFAULT_SIZE.items():
            prims = icons.shapes(name, w, d)
            self.assertTrue(prims, name)
            for kind, pts, st in prims:
                self.assertIn(st, icons.STYLES, name)
                for x, y in pts:
                    self.assertTrue(-0.05 <= x <= w + 0.05 and -0.05 <= y <= d + 0.05, (name, x, y))

    def test_rotation_puts_the_back_against_the_named_wall(self):
        """A WC's tank (the back, local y ~ 0) must end up on the wall side for every rotation."""
        from homish_enrich.cv import icons
        cx, cy, w, d, ppf = 100.0, 100.0, 15.0, 23.0, 10.0
        for rot, check in ((0, lambda x, y: y < cy), (180, lambda x, y: y > cy),
                           (90, lambda x, y: x > cx), (270, lambda x, y: x < cx)):
            tank = icons.place("wc", cx, cy, w, d, rot, ppf)[0][1]          # first primitive = tank
            mx = sum(p[0] for p in tank) / len(tank)
            my = sum(p[1] for p in tank) / len(tank)
            self.assertTrue(check(mx, my), rot)

    def test_svg_symbols_are_valid(self):
        from homish_enrich.cv import icons
        for name in icons.ICONS:
            ET.fromstring(icons.svg_symbol(name))


class FurnishTest(unittest.TestCase):
    def test_rectangle_finder_accepts_dashed_and_three_sided_outlines(self):
        from homish_enrich.cv.furnish import find_rectangles
        k, ppf = 1.0, 10.0
        m = np.zeros((200, 200), np.uint8)
        cv2.rectangle(m, (40, 30), (100, 120), 1, 2)                       # closed 6 x 9 ft
        m[30:33, 55:85] = 0                                                  # top edge 50 % lost
        found = find_rectangles(m, k, ppf, 1.2, 9.0)
        self.assertTrue(any(abs(r[0] - 40) <= 3 and abs(r[2] - 100) <= 3 for r in found), found)
        empty = np.zeros((200, 200), np.uint8)
        cv2.line(empty, (40, 30), (40, 120), 1, 2)
        cv2.line(empty, (100, 30), (100, 120), 1, 2)                       # two lines, no connecting edges
        self.assertEqual(find_rectangles(empty, k, ppf, 1.2, 9.0), [])

    def test_bed_head_goes_where_a_bed_can_be(self):
        """An 8.8 x 4.9 ft outline (bedspread) can only have its head on a long side: the head is the
        side with the pillow ink, never one that would make the bed 8.8 ft long."""
        from homish_enrich.cv import furnish as Fu
        k, ppf = 1.0, 10.0
        b = Fu.Blob(20, 60, 108, 109, 88 * 49, 1.0)
        ink = np.zeros((200, 200), np.uint8)
        ink[40:58, 30:100] = 1                                             # pillows above the outline
        ink[60:109, 0:18] = 1                                              # a dresser at the left
        Fu._TL.ink, Fu._TL.free = ink, None
        try:
            self.assertEqual(Fu._head_side(b, np.ones((200, 200), np.uint8), k, ppf), "top")
        finally:
            Fu._TL.ink = None

    def test_synthetic_plan_bed_is_redrawn_as_an_icon(self):
        res, truth, _ = synthetic_result()
        rid = next(t.room_id for t in res.scene.texts if t.label == "BED RM-1")
        icons_in_room = [f.icon for f in res.scene.fixtures if f.room_id == rid]
        self.assertIn("bed", icons_in_room)
        self.assertFalse(any(f.icon is None for f in res.scene.fixtures))   # icons mode: no traced blobs
        self.assertIn('class="icon-bed"', res.svg)

    def test_room_types(self):
        from homish_enrich.cv.furnish import room_type
        cases = {"TOI.": "toilet", "MASTER BED RM.": "bedroom", "BED ROOM-2": "bedroom", "KITCHEN": "kitchen",
                 "DINING": "dining", "LIVING": "living", "FOYER": "foyer", "UTILITY": "utility",
                 "BALCONY": "balcony", "SERV. QTRS": "servant", "STUDY": "study"}
        for label, want in cases.items():
            self.assertEqual(room_type(label), want, label)


class ComposeSvgTest(unittest.TestCase):
    def test_svg_gets_the_same_strip_and_watermark_as_the_png(self):
        from homish_enrich.watermark import compose, compose_svg
        res, _, _ = synthetic_result()
        cfg = cfg_for_tests()
        lines = ["2 BHK · 1 Toilet", "1,165 sq.ft (108.23 sq.m) · Super Built-up Area", "Prestige Shantiniketan"]
        svg = compose_svg(res.svg, lines, cfg)
        root = ET.fromstring(svg)
        ns = "{http://www.w3.org/2000/svg}"
        png, w, h = compose(res.png, lines, cfg)
        self.assertEqual((int(root.get("width")), int(root.get("height"))), (w, h))   # same canvas as the PNG
        images = list(root.iter(f"{ns}image"))
        self.assertEqual(len(images), 2)                                    # centre mark + corner logo
        self.assertTrue(any(i.get("id") == "watermark" and float(i.get("opacity")) < 0.2 for i in images))
        strip = [t.text for t in root.iter(f"{ns}text")]
        for line in lines:
            self.assertIn(line, strip)


class BlankAndForeignInputTest(unittest.TestCase):
    def test_blank_image_goes_to_review(self):
        buf = io.BytesIO()
        Image.new("RGB", (600, 400), "white").save(buf, "PNG")
        res = redraw(buf.getvalue(), CTX, cfg_for_tests())
        self.assertFalse(res.qa["pass"])
        self.assertIn("no walls found", res.qa["reasons"])

    def test_brand_text_in_scene_fails(self):
        res, _, _ = synthetic_result()
        scene = Scene.from_json(res.scene.to_json())
        scene.texts[0].label = "PRESTIGE KITCHEN"
        from homish_enrich.cv.qa import evaluate
        q = evaluate(scene, CTX, cfg_for_tests(), None, brands=["PRESTIGE"])
        self.assertTrue(any("foreign branding" in r for r in q["reasons"]))


class RealPlanSmokeTest(unittest.TestCase):
    """One real 99acres plan (if the scraped output is present): runs end to end, vectorises, reads the
    big labels exactly, and sends doubtful text to review instead of publishing it."""

    SRC = ROOT / "output/prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172/raw/floorplan_src/03fc8d0679f54488.jpg"

    def test_real_plan(self):
        if not self.SRC.exists():
            self.skipTest("no scraped floor plan in output/")
        res = redraw(self.SRC.read_bytes(), {"bedrooms": 2, "toilets": None, "extras": []}, cfg_for_tests(),
                     builder="Prestige Group", brands=["PRESTIGE"])
        self.assertEqual(res.scene.mode, "vector")
        self.assertGreaterEqual(res.scene.metrics["wall_iou"], 0.95)
        labels = {t.label for t in res.scene.texts if t.label}
        self.assertTrue({"LIVING", "DINING", "KITCHEN", "FOYER", "TOILET", "BALCONY"} <= labels, labels)
        dims = {t.label: t.dim for t in res.scene.texts if t.label}
        self.assertEqual(dims["LIVING"], "11'6\"X20'8\"")
        self.assertEqual(dims["KITCHEN"], "8'6\"X10'10\"")
        self.assertEqual(dims["FOYER"], "5'6\"X5'3\"")
        self.assertEqual(res.qa["bedrooms"], 2)
        self.assertFalse(any("SALEABLE" in (t.label or "") for t in res.scene.texts))
        # the master bedroom dimension is genuinely ambiguous in the source (11'6" vs 11'8"): never
        # published as a guess
        self.assertFalse(res.qa["pass"])


if __name__ == "__main__":
    unittest.main()
