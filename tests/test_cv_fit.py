"""
Tests for the fp-cv4 additions (Prestige Falcon City round): canonical size, stacked wall strips,
glazing in wall gaps, the entrance-triangle shape test, standard / maximum furniture sizes, clearance
zones, the wall-first bed head rule, the template shape check (contrast + stroke coverage), twin basins,
split toilets, label rejection, and the NumPy-safe scene JSON.

    python -m unittest tests.test_cv_fit -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from homish_enrich.cv import furnish as Fu, refine as R, templates as T  # noqa: E402
from homish_enrich.cv.icons import MAX_SIZE, standard_size  # noqa: E402
from homish_enrich.cv.normalise import canonical_size  # noqa: E402
from homish_enrich.cv.openings import split_glazing  # noqa: E402
from homish_enrich.cv.rooms import RoomMap  # noqa: E402
from homish_enrich.cv.scene import Door, Fixture, Room, Scene, TextBlock  # noqa: E402
from homish_enrich.cv.symbols import entrance  # noqa: E402
from homish_enrich.cv.walls import merge_stacked  # noqa: E402


class NormaliseTest(unittest.TestCase):
    def test_canonical_size_up_down_and_kept(self):
        small, f = canonical_size(np.full((300, 240, 3), 255, np.uint8), 700, 1000, 900)
        self.assertEqual(max(small.shape[:2]), 900)
        self.assertAlmostEqual(f, 3.0, places=2)
        big, f = canonical_size(np.full((1200, 1000, 3), 255, np.uint8), 700, 1000, 900)
        self.assertEqual(max(big.shape[:2]), 900)
        self.assertAlmostEqual(f, 0.75, places=2)
        same, f = canonical_size(np.full((800, 600, 3), 255, np.uint8), 700, 1000, 900)
        self.assertEqual(same.shape[:2], (800, 600))
        self.assertEqual(f, 1.0)


class WallStripsTest(unittest.TestCase):
    def test_stacked_strips_of_a_slanted_wall_end_are_joined(self):
        strips = [(100, 50, 600, 52), (101, 52, 601, 54), (99, 54, 600, 57)]     # a 7 px wall in 3 strips
        self.assertEqual(merge_stacked(strips, 2), [(99, 50, 601, 57)])

    def test_different_walls_stay_apart(self):
        rects = [(100, 50, 600, 57), (100, 57, 300, 64)]                          # half as long: a different wall
        self.assertEqual(len(merge_stacked(rects, 2)), 2)


class GlazingTest(unittest.TestCase):
    def test_lines_across_a_gap_make_a_window_an_empty_gap_a_door(self):
        thin = np.zeros((100, 200), np.uint8)
        thin[20, 10:60] = 1                                                       # glazing: 2 lines along the gap
        thin[23, 10:60] = 1
        win_gap = Door(10, 18, 60, 26, orient="h")
        door_gap = Door(110, 18, 140, 26, orient="h")
        windows, doors = split_glazing([win_gap, door_gap], thin, 1.0, door_max=40)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].x0, 10)
        self.assertEqual([d.x0 for d in doors], [110])

    def test_a_wide_empty_gap_is_neither(self):
        thin = np.zeros((100, 200), np.uint8)
        windows, doors = split_glazing([Door(10, 18, 120, 26, orient="h")], thin, 1.0, door_max=40)
        self.assertEqual((windows, doors), ([], []))


class EntranceTest(unittest.TestCase):
    def test_triangle_yes_square_no(self):
        m = np.zeros((100, 100), np.uint8)
        cv2.fillPoly(m, [np.array([[20, 20], [60, 40], [20, 60]], np.int32)], 1)
        s = entrance(m, 1.0)
        self.assertIsNotNone(s)
        self.assertAlmostEqual(abs(s.angle), 0, delta=20)                         # apex points right
        sq = np.zeros((100, 100), np.uint8)
        sq[20:60, 20:60] = 1                                                      # red tiles / furniture
        self.assertIsNone(entrance(sq, 1.0))


class SizesTest(unittest.TestCase):
    def test_standard_and_maximum_sizes(self):
        self.assertEqual(standard_size("bed", 4.3, 6.4), (4.5, 6.5))               # double bed
        self.assertEqual(standard_size("wardrobe", 7.3, 2.1), (7.3, 2.0))         # length is free
        w, d = standard_size("dining_set", 15.0, 11.0)                            # took in the rug
        self.assertEqual((w, d), MAX_SIZE["dining_set"])
        self.assertEqual(standard_size("plant", 1.3, 1.3), (1.3, 1.3))           # no standard

    def test_clearance_zone_is_in_front(self):
        wc = Fixture(room_id="r", icon="wc", cx=50, cy=12, w=16, d=24, rot=0)    # back on the top wall
        z = R.front_zone(wc, 10.0)
        x0, y0, x1, y1 = z.bounds
        self.assertAlmostEqual(y0, 24, delta=0.01)
        self.assertAlmostEqual(y1 - y0, 17.5, delta=0.01)                         # 21 in at 10 px/ft
        self.assertIsNone(R.front_zone(Fixture(room_id="r", icon="plant", cx=5, cy=5, w=5, d=5), 10.0))

    def test_items_are_kept_out_of_each_others_clearance(self):
        room = Room(id="r1", polygon=[[0, 0], [200, 0], [200, 150], [0, 150]])
        wc = Fixture(room_id="r1", icon="wc", cx=100, cy=12, w=16, d=24, rot=0, params={"source": "template"})
        tv = Fixture(room_id="r1", icon="tv_unit", cx=100, cy=30, w=40, d=12, rot=0)   # right in front of it
        out = R.refine([wc, tv], [room], [], [], ppf=10.0)
        zone = R.front_zone(next(f for f in out if f.icon == "wc"), 10.0)
        from shapely.geometry import box
        for f in out:
            if f.icon == "tv_unit":
                b = box(*R.footprint(f))
                self.assertLessEqual(b.intersection(zone).area, 0.10 * b.area)

    def test_room_edges_of_a_room_in_two_parts(self):
        from shapely.geometry import MultiPolygon, box
        mp = MultiPolygon([box(0, 0, 50, 50), box(100, 0, 150, 30)])
        edges = R._edges(mp, horizontal=True)
        self.assertEqual(len(edges), 4)


class BedHeadTest(unittest.TestCase):
    def tearDown(self):
        Fu._TL.ink = None
        Fu._TL.free = None

    def test_head_goes_against_a_wall(self):
        """A bed standing out in the room with one short side on a wall: the head is on that wall,
        even with a (dark) bedspread fold at the other end."""
        k, ppf = 1.0, 10.0
        free = np.ones((200, 200), np.uint8)
        free[:, 0:10] = 0                                                          # the left wall
        b = Fu.Blob(12, 60, 77, 110, 65 * 50, 1.0)                                # 6.5 ft long, 5 ft wide
        ink = np.zeros((200, 200), np.uint8)
        ink[60:110, 60:77] = 1                                                     # fold at the far end
        Fu._TL.ink, Fu._TL.free = ink, free
        self.assertEqual(Fu._head_side(b, free, k, ppf), "left")

    def test_corner_bed_follows_the_pillows_not_the_nearest_wall(self):
        """Walls on two sides (a corner): the pillows decide - light pillows on a filled bedspread."""
        k, ppf = 1.0, 10.0
        free = np.ones((200, 200), np.uint8)
        free[0:10, :] = 0                                                          # top wall
        free[:, 0:10] = 0                                                          # left wall
        b = Fu.Blob(11, 12, 61, 77, 50 * 65, 1.0)                                 # 5 x 6.5 ft, head at the top
        ink = np.zeros((200, 200), np.uint8)
        ink[12:77, 11:61] = 1                                                      # filled bedspread ...
        ink[15:24, 16:56] = 0                                                      # ... with light pillows at the top
        Fu._TL.ink, Fu._TL.free = ink, free
        self.assertEqual(Fu._head_side(b, free, k, ppf), "top")


def basin_symbol(h=20, w=26) -> np.ndarray:
    g = np.full((h, w), 255, np.uint8)
    cv2.rectangle(g, (1, 1), (w - 2, h - 2), 60, 1)
    cv2.ellipse(g, (w // 2, h // 2 + 1), (w // 2 - 5, h // 2 - 5), 0, 0, 360, 60, 1)
    cv2.circle(g, (w // 2, h // 2 + 1), 1, 60, -1)
    return g


class ShapeCheckTest(unittest.TestCase):
    def tpl(self, **kw):
        g = basin_symbol()
        return T.Template(name="basin", icon="basin", image=T.ink(g), back="top", ppf=10.0, rooms=["toilet"],
                          threshold=0.3, **kw)

    def test_full_symbol_passes_partial_arc_fails(self):
        t = self.tpl()
        full = T.ink(basin_symbol())
        contrast, cover = T.stroke_stats(full, t.image)
        self.assertGreater(contrast, 0.6)                                       # 99th percentile vs the peak
        self.assertGreater(cover, 0.95)
        arc = np.full((20, 26), 255, np.uint8)
        cv2.ellipse(arc, (0, 20), (24, 18), 0, 270, 360, 60, 1)                   # a door swing through it
        contrast, cover = T.stroke_stats(T.ink(arc), t.image)
        self.assertLess(cover, T.MIN_COVER)

    def test_second_basin_must_stand_beside_the_first(self):
        t = self.tpl(max_per_room=2)
        canvas = np.full((120, 200), 255, np.uint8)
        g = basin_symbol()
        canvas[2:22, 20:46] = g                                                   # back on the top wall
        canvas[2:22, 50:76] = g                                                   # its twin, same wall
        canvas[98:118, 150:176] = np.rot90(g, 2)                                  # same symbol on the far wall
        hits = T.match(canvas, {"toilet": [(0, 0, 199, 119)]}, [t], ppf=10.0, scales=(1.0,))
        self.assertEqual(sorted(round(h.cx) for h in hits), [33, 63])


class SideTableSpacingTest(unittest.TestCase):
    def test_second_side_table_must_be_across_the_bed(self):
        g = np.full((14, 14), 255, np.uint8)
        cv2.rectangle(g, (1, 1), (12, 12), 60, 1)
        cv2.circle(g, (7, 7), 3, 60, 1)
        t = T.Template(name="st", icon="side_table", image=T.ink(g), back="top", ppf=10.0, rooms=["bedroom"],
                       threshold=0.5, max_per_room=2)
        canvas = np.full((100, 200), 255, np.uint8)
        canvas[2:16, 20:34] = g                                                   # left of the bed
        canvas[2:16, 36:50] = g                                                   # right beside it: same table
        canvas[2:16, 120:134] = g                                                 # across the bed (10 ft away)
        hits = T.match(canvas, {"bedroom": [(0, 0, 199, 99)]}, [t], ppf=10.0, scales=(1.0,))
        xs = sorted(round(h.cx) for h in hits)
        self.assertEqual(len(xs), 2)
        self.assertGreater(xs[1] - xs[0], 30)


class RoomKindsTest(unittest.TestCase):
    def test_unlabelled_half_of_a_toilet_is_searched_as_toilet(self):
        labels = np.zeros((100, 100), np.int32)
        labels[0:49, 0:40] = 1                                                    # the WC half, no label
        labels[50:80, 0:40] = 2                                                   # the labelled half
        labels[0:80, 42:100] = 3                                                  # the living room
        rooms = [Room("a", [[0, 0], [40, 0], [40, 49], [0, 49]], kind="unlabelled", area_px=40 * 49),
                 Room("b", [[0, 50], [40, 50], [40, 80], [0, 80]], kind="room", area_px=1200),
                 Room("c", [[42, 0], [100, 0], [100, 80], [42, 80]], kind="room", area_px=58 * 80)]
        rm = RoomMap(k=1.0, labels=labels, rooms=rooms, by_label={1: "a", 2: "b", 3: "c"})
        kinds = {"a": set(), "b": {"toilet"}, "c": {"living"}}
        Fu._inherit_wet_kinds(rooms, rm, kinds, ppf=10.0)
        self.assertEqual(kinds["a"], {"toilet"})
        self.assertEqual(kinds["c"], {"living"})

    def test_hit_on_a_room_label_is_rejected(self):
        h = T.Hit(icon="basin", template="b", x0=100, y0=100, x1=120, y1=116, back="top", score=0.7)
        self.assertTrue(Fu._on_text(h, [(95, 104, 160, 120)]))
        self.assertFalse(Fu._on_text(h, [(130, 104, 160, 120)]))


class ScaleTest(unittest.TestCase):
    def test_misread_pair_loses_to_plausible_pair(self):
        """Two toilets misread as "56'3"" agree with each other just as two good rooms do; the plan-size
        bounds and the plausibility filter keep the real scale."""
        from homish_enrich.cv import scale as SC
        from homish_enrich.cv.text import parse_dim
        good = [(parse_dim("10'0\"x8'0\"")[0][0], 190, 153), (parse_dim("7'6\"x12'0\"")[0][0], 142, 231)]
        bad = [(parse_dim("9'3\"x56'3\"")[0][0], 75, 119), (parse_dim("8'3\"x56'9\"")[0][0], 70, 109)]
        self.assertFalse(SC.plausible_dim(bad[0][0], "TOILET"))
        self.assertTrue(SC.plausible_dim(good[0][0], "STUDY ROOM"))
        s, _ = SC.solve(bad + good, 0.12, SC.plan_bounds(800))
        self.assertAlmostEqual(s, 19.1, delta=0.5)

    def test_scale_from_listing_area(self):
        from homish_enrich.cv.scale import from_area
        # 900 sq ft of carpet drawn at 20 px/ft -> 360000 px^2 of room floor
        self.assertAlmostEqual(from_area(360000, 900, "Carpet Area"), 20.0, places=3)
        self.assertAlmostEqual(from_area(0.70 * 360000, 900, "Super Built-up Area"), 20.0, places=3)
        self.assertIsNone(from_area(360000, None, None))


class PlannedBedTest(unittest.TestCase):
    """A 12 x 14 ft bedroom at 10 px/ft (120 x 140 px), door in the bottom wall near the left corner,
    window in the right wall."""
    ppf, k = 10.0, 1.0

    def setUp(self):
        self.room = Room("r1", [[0, 0], [120, 0], [120, 140], [0, 140]], kind="room", area_px=120 * 140)
        self.m = np.zeros((160, 140), np.uint8)
        self.m[0:140, 0:120] = 1
        self.zone = np.zeros_like(self.m)
        cv2.circle(self.zone, (10, 140), 32, 1, -1)                             # the door swing
        self.door = Door(10, 138, 40, 142, orient="h", hinge=[10, 140], swing=-1, detected=True)
        from homish_enrich.cv.scene import Window
        self.win = Window(118, 40, 122, 100, orient="v")

    def test_head_on_a_solid_wall_clear_of_door_with_side_tables(self):
        out = Fu.plan_bed(self.room, self.m, self.k, self.ppf, self.zone, [self.door, self.win], [], master=True)
        bed = next(f for f in out if f.icon == "bed")
        side = R.SIDE_OF_ROT[bed.rot]
        self.assertIn(side, ("top", "left"))                                   # not the door wall, not the window
        self.assertGreaterEqual(bed.w, 5.0 * self.ppf)                         # queen or king in a 12 x 14 room
        x0, y0, x1, y1 = Fu._box(bed)
        self.assertGreaterEqual(x0, -0.5)
        self.assertLessEqual(y1, 140.5)
        self.assertEqual(self.zone[int(y0):int(y1), int(x0):int(x1)].sum(), 0)  # out of the door swing
        self.assertEqual(sum(f.icon == "side_table" for f in out), 2)

    def test_found_side_tables_fix_the_head_wall(self):
        a = Fu._fx("r1", "side_table", 30, 8, 15, 15, "right")                 # round symbols: rotation is noise
        b = Fu._fx("r1", "side_table", 100, 8, 15, 15, "right")
        out = Fu.plan_bed(self.room, self.m, self.k, self.ppf, self.zone, [self.door], [a, b])
        self.assertEqual(len(out), 1)
        bed = out[0]
        self.assertEqual(R.SIDE_OF_ROT[bed.rot], "top")
        self.assertAlmostEqual(bed.cx, 65, delta=0.5)                          # between the tables
        self.assertEqual(a.params["group"], bed.params["group"])

    def test_tiny_room_gets_no_bed(self):
        small = Room("r2", [[0, 0], [50, 0], [50, 60], [0, 60]], kind="room", area_px=3000)
        self.assertEqual(Fu.plan_bed(small, self.m, self.k, self.ppf, self.zone), [])


class LeakRecoveryTest(unittest.TestCase):
    def test_labelled_room_leaking_through_a_gap_is_closed(self):
        from homish_enrich.cv.rooms import recover
        bar = np.zeros((300, 300), np.uint8)
        cv2.rectangle(bar, (20, 20), (280, 280), 1, 3)                          # the unit's outline
        cv2.line(bar, (20, 150), (280, 150), 1, 3)                              # a wall between two rooms
        cv2.line(bar, (150, 150), (150, 280), 1, 3)                             # lower half: two rooms
        bar[190:240, 277:284] = 0                                               # lower right room: a gap (missed window)
        rm = RoomMap(k=1.0, labels=np.zeros((300, 300), np.int32))
        rid = recover(rm, bar, 215, 215)
        self.assertIsNotNone(rid)
        self.assertEqual(rm.at(215, 215), rid)
        self.assertIsNone(rm.at(150, 80))                                       # the closed upper room untouched
        self.assertIsNone(rm.at(80, 215))                                       # nor its neighbour
        self.assertIsNone(rm.at(295, 215))                                      # the outside stays outside


class SceneJsonTest(unittest.TestCase):
    def test_numpy_values_serialise(self):
        s = Scene(width=np.int64(900), height=900, px_per_ft=np.float32(19.5))
        s.texts.append(TextBlock(id="t1", label="BED", label_box=[np.float64(1.5), 2, 3, 4]))
        d = json.loads(s.to_json())
        self.assertEqual(d["width"], 900)
        self.assertAlmostEqual(d["px_per_ft"], 19.5, places=3)


if __name__ == "__main__":
    unittest.main()
