"""
Tests for the fp-cv3 additions: builder-symbol template matching, the placement solver, the hatch
engine (PAT semantics, CADCraft library), DXF export (R12, AIA layers, blocks), JPEG deblocking and
sub-pixel wall edges (VectorCraft trace ideas), the room schedule and the bundled Inter fonts.

    python -m unittest tests.test_cv_craft -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from homish_enrich.cv import hatch as H, refine as R, templates as T  # noqa: E402
from homish_enrich.cv.dxf import read_dxf_summary, scene_to_dxf  # noqa: E402
from homish_enrich.cv.normalise import block_grid, deblock  # noqa: E402
from homish_enrich.cv.scene import Door, Fixture, Room, Scene, TextBlock, Wall  # noqa: E402
from homish_enrich.cv.walls import refine_subpixel  # noqa: E402


def wc_symbol(h=28, w=18) -> np.ndarray:
    """A WC drawn like a builder's symbol: tank at the bottom (back = bottom), bowl above."""
    g = np.full((h, w), 255, np.uint8)
    cv2.rectangle(g, (1, h - 8), (w - 2, h - 2), 60, 1)
    cv2.ellipse(g, (w // 2, h // 2 - 2), (w // 2 - 2, h // 2 - 4), 0, 0, 360, 60, 1)
    cv2.circle(g, (w // 2, h // 2 - 2), 2, 60, -1)
    return g


class TemplateMatchingTest(unittest.TestCase):
    def test_finds_rotated_symbols_and_their_wall_side(self):
        tpl = wc_symbol()
        t = T.Template(name="wc", icon="wc", image=T.ink(tpl), back="bottom", ppf=10.0, rooms=["toilet"],
                       threshold=0.7, max_per_room=1)
        canvas = np.full((200, 300), 235, np.uint8)               # light floor tint
        cv2.line(canvas, (0, 100), (300, 100), 200, 1)             # a tile joint, to be ignored
        canvas[20:48, 30:48] = tpl                                 # back at the bottom
        canvas[120:138, 200:228] = np.rot90(tpl, 1)                # rotated: back to the right
        regions = {"toilet": [(0, 0, 150, 99), (150, 101, 299, 199)]}
        hits = T.match(canvas, regions, [t], ppf=10.0, scales=(1.0,))
        self.assertEqual(len(hits), 2, hits)
        a = next(h for h in hits if h.cx < 150)
        b = next(h for h in hits if h.cx >= 150)
        self.assertEqual((a.back, b.back), ("bottom", "right"))
        self.assertAlmostEqual(a.cx, 39, delta=1.5)
        self.assertAlmostEqual(b.cy, 129, delta=1.5)
        self.assertAlmostEqual(a.along, 18, delta=1)
        self.assertAlmostEqual(b.along, 18, delta=1)                # size along its own wall, whatever the rotation

    def test_per_room_limit_keeps_the_best(self):
        tpl = wc_symbol()
        t = T.Template(name="wc", icon="wc", image=T.ink(tpl), back="bottom", ppf=10.0, rooms=["toilet"],
                       threshold=0.5, max_per_room=1)
        canvas = np.full((100, 200), 255, np.uint8)
        canvas[10:38, 10:28] = tpl
        noisy = tpl.copy()
        noisy[5:12, 3:15] = 255                                   # a damaged second copy
        canvas[10:38, 100:118] = noisy
        hits = T.match(canvas, {"toilet": [(0, 0, 199, 99)]}, [t], ppf=10.0, scales=(1.0,))
        self.assertEqual(len(hits), 1)
        self.assertLess(hits[0].cx, 50)                            # the clean one

    def test_prestige_templates_are_valid(self):
        tpls = T.load(ROOT / "assets" / "cv_profiles" / "templates" / "prestige")
        self.assertGreaterEqual(len(tpls), 7)
        from homish_enrich.cv.icons import ICONS
        for t in tpls:
            self.assertIn(t.icon, ICONS)
            self.assertIn(t.back, ("top", "bottom", "left", "right"))
            self.assertTrue(t.rooms)


class PlacementSolverTest(unittest.TestCase):
    def room(self):
        return Room(id="r1", polygon=[[0, 0], [200, 0], [200, 150], [0, 150]])

    def test_snaps_flush_to_the_wall_it_backs_onto(self):
        f = Fixture(room_id="r1", icon="wardrobe", cx=100, cy=25, w=60, d=20, rot=0)    # 15 px off the top wall
        out = R.refine([f], [self.room()], [], [], ppf=10.0)
        x0, y0, x1, y1 = R.footprint(out[0])
        self.assertAlmostEqual(y0, 0.0, delta=0.6)

    def test_keeps_clear_of_a_door_swing(self):
        door = Door(80, -2, 110, 2, orient="h", hinge=[80, 0], swing=1, detected=True)      # opens into the room
        f = Fixture(room_id="r1", icon="tv_unit", cx=95, cy=8, w=40, d=12, rot=0)
        out = R.refine([f], [self.room()], [door], [], ppf=10.0)
        b = R.footprint(out[0])
        from shapely.geometry import box
        for k in R.door_keepouts([door], 10.0):
            self.assertLess(box(*b).intersection(k).area, 0.05 * box(*b).area)

    def test_resolves_collisions_and_moves_side_tables_with_their_bed(self):
        bed = Fixture(room_id="r1", icon="bed", cx=100, cy=43.5, w=50, d=65, rot=0, params={"group": "g"})
        st = Fixture(room_id="r1", icon="side_table", cx=65, cy=20, w=15, d=15, rot=0, params={"group": "g"})
        ward = Fixture(room_id="r1", icon="wardrobe", cx=105, cy=10, w=60, d=20, rot=0)    # collides with the bed
        out = R.refine([bed, st, ward], [self.room()], [], [], ppf=10.0)
        from shapely.geometry import box
        boxes = {f.icon: box(*R.footprint(f)) for f in out}
        self.assertIn("bed", boxes)
        if "wardrobe" in boxes:
            self.assertLess(boxes["bed"].intersection(boxes["wardrobe"]).area, 0.07 * boxes["wardrobe"].area)
        bed_out = next(f for f in out if f.icon == "bed")
        st_out = next(f for f in out if f.icon == "side_table")
        # the bed moved up to the wall; its side table moved with it and stands flush with the same wall,
        # still beside the bed head
        self.assertAlmostEqual(R.footprint(bed_out)[1], 0.0, delta=1.0)
        self.assertAlmostEqual(R.footprint(st_out)[1], 0.0, delta=1.0)
        self.assertLessEqual(R.footprint(st_out)[2], R.footprint(bed_out)[0] + 1.0)

    def test_item_that_cannot_fit_its_room_is_dropped(self):
        f = Fixture(room_id="r1", icon="sofa_set", cx=100, cy=75, w=400, d=300, rot=0)
        self.assertEqual(R.refine([f], [self.room()], [], [], ppf=10.0), [])


class HatchTest(unittest.TestCase):
    square = [[0, 0], [100, 0], [100, 100], [0, 100]]

    def test_continuous_grid(self):
        segs = H.hatch("HM-TILE24", self.square, scale=10.0)        # 2 ft tiles at 10 px/ft -> 20 px
        horiz = [s for s in segs if abs(s[0][1] - s[1][1]) < 1e-6]
        self.assertEqual(len(horiz), 6)                             # y = 0, 20, ..., 100 (edges included)
        self.assertTrue(all(abs(abs(s[1][0] - s[0][0]) - 100) < 1e-6 for s in horiz))

    def test_dashed_family_makes_staggered_plank_joints(self):
        segs = H.hatch("HM-PLANK", self.square, scale=40.0)         # 0.5 ft boards = 20 px
        joints = [s for s in segs if abs(s[0][0] - s[1][0]) < 1e-6 and abs(s[0][1] - s[1][1]) > 0]
        self.assertTrue(joints)
        self.assertTrue(all(abs(abs(s[1][1] - s[0][1]) - 20) < 1e-6 or abs(s[1][1] - s[0][1]) < 20 for s in joints))
        xs = sorted({round(s[0][0], 3) for s in joints})
        ys_by_x = {x: sorted(round(min(s[0][1], s[1][1]), 3) for s in joints if round(s[0][0], 3) == x) for x in xs}
        firsts = [v[0] for v in ys_by_x.values() if v]
        self.assertGreater(len(set(firsts)), 1)                     # joints are staggered between columns

    def test_clipped_to_polygon(self):
        tri = [[0, 0], [100, 0], [0, 100]]
        for (x0, y0), (x1, y1) in H.hatch("ANSI37", tri, scale=100.0):
            for x, y in ((x0, y0), (x1, y1)):
                self.assertLessEqual(x + y, 100 + 1e-6)

    def test_cadcraft_patterns_present(self):
        for name in ("ANSI31", "ANSI37", "LINE", "NET", "SQUARE", "BRICK", "DOTS"):
            self.assertIn(name, H.PATTERNS)


def small_scene() -> Scene:
    sc = Scene(width=300, height=200, px_per_ft=10.0)
    sc.walls = [Wall(0, 0, 200, 5, "outer"), Wall(0, 145, 200, 150, "outer"), Wall(0, 0, 5, 150, "outer"),
                Wall(195, 0, 200, 150, "outer")]
    sc.rooms = [Room(id="r1", polygon=[[5, 5], [195, 5], [195, 145], [5, 145]], text_ids=["t1"])]
    sc.texts = [TextBlock(id="t1", label="BED ROOM-2", label_box=[80, 60, 120, 70], dim="12'0\"X13'0\"",
                          dim_box=[82, 72, 118, 80], room_id="r1")]
    sc.fixtures = [Fixture(room_id="r1", icon="bed", cx=100, cy=40, w=50, d=67, rot=0),
                   Fixture(room_id="r1", icon="wc", cx=180, cy=100, w=15, d=23, rot=90)]
    sc.doors = [Door(90, 145, 120, 150, orient="h", hinge=[90, 147.5], swing=-1, detected=True)]
    return sc


class DxfTest(unittest.TestCase):
    def test_well_formed_with_aia_layers_and_blocks(self):
        dxf = scene_to_dxf(small_scene())
        self.assertTrue(dxf.isascii())
        s = read_dxf_summary(dxf)
        self.assertEqual(s["sections"], ["HEADER", "TABLES", "BLOCKS", "ENTITIES"])
        self.assertTrue({"A-WALL", "A-DOOR", "A-GLAZ", "A-FURN", "P-FIXT", "A-ANNO", "A-AREA"} <= s["layers"])
        self.assertEqual(s["counts"][("SOLID", "A-WALL")], 4)
        self.assertEqual(len(s["inserts"]), 2)
        self.assertTrue(set(s["inserts"]) <= s["blocks"])
        self.assertIn(("ARC", "A-DOOR"), s["counts"])
        self.assertIn("$ACADVER\n1\nAC1009", dxf)

    def test_rotation_and_units(self):
        dxf = scene_to_dxf(small_scene(), textures=False)
        lines = dxf.splitlines()
        i = lines.index("INSERT", lines.index("ENTITIES"))
        tags = {}
        j = i + 1
        while lines[j] != "0":
            tags[lines[j]] = lines[j + 1]
            j += 2
        # first INSERT is the bed at (100, 40) px, 10 px/ft -> (120, -48) inches, back to the top -> 0 degrees
        self.assertAlmostEqual(float(tags["10"]), 120.0, places=3)
        self.assertAlmostEqual(float(tags["20"]), -48.0, places=3)
        self.assertAlmostEqual(float(tags["50"]), 0.0, places=3)
        k = lines.index("INSERT", j)
        tags2 = {}
        j = k + 1
        while lines[j] != "0":
            tags2[lines[j]] = lines[j + 1]
            j += 2
        self.assertAlmostEqual(float(tags2["50"]), 270.0, places=3)     # WC back to the right


class DeblockTest(unittest.TestCase):
    def blocky(self):
        rng = np.random.default_rng(3)
        img = np.zeros((96, 128), np.float32)
        for by in range(0, 96, 8):
            for bx in range(0, 128, 8):
                img[by:by + 8, bx:bx + 8] = 200 + rng.integers(-4, 5)          # small per-block steps
        img[:, 60:] -= 120                                                       # a real edge (large step)
        return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def test_grid_found_steps_smoothed_edges_kept(self):
        img = self.blocky()
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.assertEqual(block_grid(g, 1), 0)
        out = cv2.cvtColor(deblock(img), cv2.COLOR_BGR2GRAY).astype(int)
        steps_before = np.abs(np.diff(g.astype(int), axis=1))[:, 7::8][:, :6].mean()
        steps_after = np.abs(np.diff(out, axis=1))[:, 7::8][:, :6].mean()
        self.assertLess(steps_after, 0.5 * steps_before)
        self.assertGreater(abs(out[:, 61].mean() - out[:, 58].mean()), 100)    # the real edge is untouched

    def test_clean_image_is_unchanged(self):
        img = np.full((64, 64, 3), 230, np.uint8)
        cv2.rectangle(img, (10, 10), (40, 40), (30, 30, 30), -1)
        self.assertTrue(np.array_equal(deblock(img), img))


class SubpixelTest(unittest.TestCase):
    def test_wall_edges_found_to_a_fraction_of_a_pixel(self):
        g = np.full((80, 120), 245, np.float32)
        top, bottom = 30.4, 36.7                                   # true edges of a horizontal wall
        for y in range(80):
            cov = np.clip(min(y + 1, bottom) - max(y, top), 0, 1)
            g[y, :] = 245 - cov * (245 - 40)
        wall = Wall(10, 30.0, 110, 37.0, "outer")
        info = refine_subpixel([wall], g.astype(np.uint8))
        self.assertGreater(info["subpixel_edges"], 0)
        self.assertAlmostEqual(wall.y0, top, delta=0.15)
        self.assertAlmostEqual(wall.y1, bottom, delta=0.15)


class RoomScheduleAndFontsTest(unittest.TestCase):
    def test_area_from_the_written_dimension(self):
        rows = small_scene().room_schedule()
        self.assertEqual(rows[0]["area_sqft"], 156.0)              # 12'0" x 13'0"
        self.assertEqual(rows[0]["area_source"], "dimension")

    def test_area_from_the_drawing_without_a_dimension(self):
        sc = small_scene()
        sc.texts[0].dim = None
        rows = sc.room_schedule()
        self.assertEqual(rows[0]["area_source"], "drawing")
        self.assertEqual(rows[0]["area_sqft"], round(190 * 140 / 100))

    def test_inter_is_bundled(self):
        from PIL import ImageFont
        for name in ("Inter-Regular", "Inter-SemiBold", "Inter-Bold"):
            f = ImageFont.truetype(str(ROOT / "assets" / "fonts" / f"{name}.ttf"), 20)
            self.assertEqual(f.getname()[0], "Inter")
        self.assertTrue((ROOT / "assets" / "fonts" / "OFL.txt").exists())


if __name__ == "__main__":
    unittest.main()
