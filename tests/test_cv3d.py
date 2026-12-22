"""
Offline tests for the 3D floor plans (homish_enrich/cv3d, PLAN_3d_floorplan.md): mesh building and winding,
triangulation, scene -> 3D (walls, lintels, windows by what lies on each side, door leaves, floors, slab,
furniture), the glTF writer, the CPU renderer (rasteriser, determinism) and the floor-plan stage / bundle.

    python -m unittest tests.test_cv3d -v
"""

from __future__ import annotations

import copy
import io
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from homish_enrich.cv.icons import DEFAULT_SIZE  # noqa: E402
from homish_enrich.cv.scene import Door, Fixture, Room, Scene, TextBlock, Wall, Window  # noqa: E402
from homish_enrich.cv3d import build_3d, check  # noqa: E402
from homish_enrich.cv3d.build import Options, _window_kind, build_model, merge_openings, opening_band  # noqa: E402
from homish_enrich.cv3d.furniture import MODELS, build_icon, place_matrix  # noqa: E402
from homish_enrich.cv3d.gltf import read_glb, to_glb, validate_glb  # noqa: E402
from homish_enrich.cv3d.mesh import FT, MeshBuilder, signed_area, triangulate  # noqa: E402
from homish_enrich.cv3d.patterns import PATTERNS, PERIOD, texture  # noqa: E402
from homish_enrich.cv3d.raster import RenderOptions, View, rasterize, render  # noqa: E402

PPF = 10.0                       # px per foot in the synthetic scene
FAST = {"max_long_edge": 360, "supersample": 1, "shadow_map": 512, "labels": False}


def two_room_scene() -> Scene:
    """40 x 20 ft unit: BED ROOM (left) | TOILET (right), a door with a detected swing in the partition,
    a window to the outside in each room, a bed. Walls 5 px (6 in) thick, gaps left for the openings."""
    walls = [Wall(0, 0, 280, 5, "outer"), Wall(320, 0, 400, 5, "outer"),            # top, toilet window gap
             Wall(0, 195, 60, 200, "outer"), Wall(120, 195, 400, 200, "outer"),      # bottom, bedroom window gap
             Wall(0, 0, 5, 200, "outer"), Wall(395, 0, 400, 200, "outer"),
             Wall(197.5, 5, 202.5, 80, "inner"), Wall(197.5, 110, 202.5, 195, "inner")]
    door = Door(197.5, 80, 202.5, 110, "v", hinge=[200.0, 80.0], swing=1, detected=True)
    windows = [Window(280, 0, 320, 5, "h"), Window(60, 195, 120, 200, "h")]
    rooms = [Room("r1", [[5, 5], [197.5, 5], [197.5, 195], [5, 195]], "room", 0, ["t1"]),
             Room("r2", [[202.5, 5], [395, 5], [395, 195], [202.5, 195]], "room", 0, ["t2"])]
    texts = [TextBlock("t1", label="BED ROOM", label_box=[80, 90, 120, 100], dim="12'0\"X18'0\"",
                       dim_box=[80, 102, 120, 110], room_id="r1"),
             TextBlock("t2", label="TOILET", label_box=[280, 90, 320, 100], room_id="r2")]
    fixtures = [Fixture("r1", icon="bed", cx=100, cy=45, w=50, d=67.5, rot=0),
                Fixture("r2", icon="wc", cx=300, cy=20, w=15, d=23, rot=0)]
    return Scene(width=400, height=200, px_per_ft=PPF, walls=walls, windows=windows, doors=[door], rooms=rooms,
                 texts=texts, fixtures=fixtures)


def boxes_of(node):
    """Triangles of a node -> (ymin, ymax) per connected 12-triangle box, coarse: all Y values."""
    return np.concatenate([p.positions for p in node.prims])


class MeshTest(unittest.TestCase):
    def test_box_faces_point_outwards(self):
        b = MeshBuilder()
        b.box(0, 2, 0, 1, 0, 3, "wall", bottom=True)
        n = b.node("b", "walls")
        P = np.concatenate([p.positions for p in n.prims]).reshape(-1, 3, 3)
        c = np.array([1, 0.5, 1.5])
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        self.assertTrue((np.einsum("ij,ij->i", fn, P.mean(1) - c) > 0).all())
        self.assertEqual(n.triangles, 12)

    def test_concave_prism_triangulation_and_winding(self):
        L = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)]               # L-shaped room, 6 m2
        tris = triangulate(L)
        self.assertAlmostEqual(sum(abs(signed_area(t)) for t in tris), 6.0, places=6)
        b = MeshBuilder()
        b.prism(L, 0, 2.5, "wall")
        P = np.concatenate([p.positions for p in b.node("p", "walls").prims]).reshape(-1, 3, 3)
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        top = fn[:, 1] > 0.5
        self.assertAlmostEqual(0.5 * np.linalg.norm(fn[top], axis=1).sum(), 6.0, places=6)
        # every side face points away from the solid: a point just outside along the normal is outside the L
        from shapely.geometry import Point, Polygon
        poly = Polygon(L)
        side = np.abs(fn[:, 1]) < 1e-6
        for t, n in zip(P[side], fn[side]):
            m = t.mean(0) + 0.01 * n / np.linalg.norm(n)
            self.assertFalse(poly.contains(Point(m[0], m[2])))

    def test_transformed_cylinder_keeps_winding(self):
        b = MeshBuilder()
        with b.frame(place_matrix(1.0, 2.0, 0.0, 2.0, 2.0, 90)):
            b.cylinder(1, 1, 0.5, 0.5, 0, 1, "steel")
        P = np.concatenate([p.positions for p in b.node("c", "f").prims]).reshape(-1, 3, 3)
        c = P.reshape(-1, 3).mean(0)
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        self.assertTrue((np.einsum("ij,ij->i", fn, P.mean(1) - c) > 0).all())


class FurnitureTest(unittest.TestCase):
    def test_every_icon_has_a_model_inside_its_footprint(self):
        self.assertEqual(set(MODELS), set(DEFAULT_SIZE))
        for icon, (w, d) in DEFAULT_SIZE.items():
            b = MeshBuilder()
            build_icon(b, icon, w, d)
            self.assertFalse(b.empty, icon)
            P = np.concatenate([p.positions for p in b.node(icon, "furniture").prims])
            lo, hi = P.min(0), P.max(0)
            tol = 0.12                                                   # handles / mirrors stand proud a little
            self.assertGreaterEqual(lo[0], -tol, icon)
            self.assertLessEqual(hi[0], w + tol, icon)
            self.assertGreaterEqual(lo[2], -tol, icon)
            self.assertLessEqual(hi[2], d + tol, icon)
            self.assertGreaterEqual(lo[1], -1e-6, icon)
            self.assertLess(hi[1], 7.5, icon)                           # under the cut height (feet)

    def test_rotation_matches_the_2d_icon(self):
        """rot 90 = back against the wall on the right: the bed's headboard (tall part) is on the +X side."""
        b = MeshBuilder()
        with b.frame(place_matrix(0, 0, 0, 5.0, 6.75, 90)):
            build_icon(b, "bed", 5.0, 6.75)
        P = np.concatenate([p.positions for p in b.node("bed", "f").prims])
        self.assertAlmostEqual(P[:, 0].max() - P[:, 0].min(), 6.75 * FT, places=3)   # length now along X
        tall = P[P[:, 1] > 2.5 * FT]
        self.assertGreater(tall[:, 0].mean(), 0)


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = two_room_scene()
        cls.model = build_model(cls.scene, Options())

    def node(self, name):
        return next(n for n in self.model.nodes if n.name == name)

    def test_walls_extruded_to_wall_height_in_metres(self):
        P = boxes_of(self.node("walls"))
        self.assertAlmostEqual(P[:, 1].max(), 10 * FT, places=4)
        self.assertAlmostEqual(P[:, 0].max(), 400 / PPF * FT, places=4)              # 40 ft wide
        self.assertAlmostEqual(P[:, 2].max(), 200 / PPF * FT, places=4)              # 20 ft deep
        caps = [p for p in self.node("walls").prims if p.material == "wall_cap"]
        self.assertTrue(caps and np.allclose(caps[0].normals[:, 1], 1))

    def test_door_gets_a_lintel_and_an_open_leaf(self):
        self.assertEqual(self.model.stats["lintels"], 1)
        self.assertEqual(self.model.stats["door_leaves"], 1)
        P = boxes_of(self.node("doors"))
        # the leaf stands open 90 degrees into the +x room: it runs along X from the hinge, 3 ft long
        self.assertAlmostEqual(P[:, 0].max() - 200 / PPF * FT, 30 / PPF * FT, delta=0.05)
        self.assertLess(P[:, 1].max(), 7 * FT + 1e-6)

    def test_windows_by_what_lies_on_each_side(self):
        self.assertEqual(self.model.stats["windows"], {"ventilator": 1, "window": 1})
        self.assertEqual(_window_kind("balcony", "outside"), "railing")
        self.assertEqual(_window_kind("living", "balcony"), "sliding")
        self.assertEqual(_window_kind("toilet", "outside"), "ventilator")
        self.assertEqual(_window_kind("kitchen", "outside"), "kitchen")
        sills = [p for p in self.node("lintels_sills").prims if p.material == "sill"]
        heights = sorted({round(float(y) / FT, 2) for p in sills for y in p.positions[:, 1]})
        self.assertEqual(heights, [2.5, 4.5])                                         # room window, toilet ventilator

    def test_floors_by_room_type_with_finish_pattern(self):
        f1, f2 = self.node("floor_r1"), self.node("floor_r2")
        self.assertEqual(f1.prims[0].material, "floor_wood")
        self.assertEqual(f2.prims[0].material, "floor_wet")
        self.assertEqual(f1.pattern["kind"], "planks")
        self.assertEqual(f1.pattern["angle"], 0)                                      # planks along the long side
        self.assertEqual(f1.extras["labels"], ["BED ROOM"])
        self.assertEqual(round(f1.extras["area_sqft"]), round(19.25 * 19))

    def test_furniture_at_the_2d_position(self):
        P = boxes_of(next(n for n in self.model.nodes if n.name.startswith("bed")))
        self.assertAlmostEqual((P[:, 0].min() + P[:, 0].max()) / 2, 100 / PPF * FT, delta=0.02)
        self.assertAlmostEqual(P[:, 2].min(), (45 - 33.75) / PPF * FT, delta=0.02)      # head against the wall

    def test_labels_and_qa(self):
        self.assertEqual([l.lines for l in self.model.labels], [["BED ROOM", "12'0\"X18'0\""], ["TOILET"]])
        qa = check(self.model, self.scene, None)
        self.assertTrue(qa["pass"], qa)

    def test_merge_stacked_door_slices_and_band(self):
        slices = [Door(100, 50, 130, 51.5, "h"), Door(100, 51.5, 130, 53, "h", hinge=[100, 52], swing=1),
                  Door(101, 53, 130, 54, "h")]
        merged = merge_openings(slices, tol=1.5)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].y0, merged[0].y1, merged[0].hinge), (50, 54, [100, 52]))
        walls = [Wall(0, 48, 100, 56, "inner"), Wall(130, 48, 300, 56, "inner")]
        lo, hi, jambs = opening_band(merged[0], walls, 2.0, 8.0)
        self.assertEqual((lo, hi, jambs), (48, 56, 2))                               # widened to the wall band


class GltfTest(unittest.TestCase):
    def test_glb_is_valid_and_self_describing(self):
        model = build_model(two_room_scene(), Options())
        data = to_glb(model.nodes, extras={"units": "metres"})
        info = validate_glb(data)
        self.assertEqual(info["triangles"], model.triangles)
        self.assertGreaterEqual(info["textures"], 2)                                  # planks + small tiles
        js, _ = read_glb(data)
        names = [n["name"] for n in js["nodes"]]
        self.assertEqual(names[0], "floor_plan")
        self.assertIn("walls", names)
        self.assertIn("floor_r1", names)
        glass = [m for m in js["materials"] if m["name"] == "glass"][0]
        self.assertEqual(glass["alphaMode"], "BLEND")
        self.assertEqual(js["asset"]["version"], "2.0")

    def test_validate_rejects_a_broken_file(self):
        data = bytearray(to_glb(build_model(two_room_scene(), Options()).nodes))
        data[8] ^= 0xFF                                                               # total length
        with self.assertRaises(ValueError):
            validate_glb(bytes(data))

    def test_textures_tile(self):
        for kind in PATTERNS:
            t = texture(kind, (200, 180, 150), 64).astype(int)
            self.assertLess(np.abs(t[0] - t[-1]).mean(), 40, kind)                    # rows wrap (same board)
            u = np.array([0.1, 0.1 + PERIOD[kind][0]])
            v = np.array([0.2, 0.2 + PERIOD[kind][1]])
            f = PATTERNS[kind](u, v)
            self.assertAlmostEqual(float(f[0]), float(f[1]), places=4, msg=kind)      # exactly periodic


class RasterTest(unittest.TestCase):
    def test_coverage_and_depth_test(self):
        X = np.array([[0, 10, 0], [10, 10, 0]], float)                              # a 10 x 10 square
        Y = np.array([[0, 0, 10], [0, 10, 10]], float)
        Z = np.array([[5, 5, 5], [5, 5, 5]], float)
        z, ib, _, _ = rasterize(X, Y, Z, 10, 10, ids=np.array([0, 1], np.int32))
        self.assertTrue(np.isfinite(z).all())                                         # a square, no cracks
        self.assertEqual(int((ib == 0).sum() + (ib == 1).sum()), 100)
        # a nearer triangle over it wins
        z2, ib2, _, _ = rasterize(np.array([[0, 10, 0]], float), np.array([[0, 0, 10]], float),
                                  np.array([[1, 1, 1]], float), 10, 10, ids=np.array([7], np.int32), zbuf=z, ibuf=ib)
        self.assertEqual(int((ib2 == 7).sum()), 55)

    def test_render_is_deterministic_and_draws_the_plan(self):
        model = build_model(two_room_scene(), Options(), wall_height_ft=7.5)
        ro = RenderOptions(long_edge=320, supersample=1, shadow_map=512)
        a = render(model, View("top", 0, 89.5), ro)
        b = render(model, View("top", 0, 89.5), ro)
        self.assertEqual(a[0], b[0])
        img = np.asarray(Image.open(io.BytesIO(a[0])).convert("L"))
        self.assertEqual(img.shape[1], 320)
        self.assertGreater((img < 90).mean(), 0.02)                                   # charcoal wall caps
        self.assertGreater((img > 200).mean(), 0.2)                                   # light floors + ground

    def test_build_3d_views_and_glb(self):
        res = build_3d(two_room_scene(), {**FAST, "views": ["axo", "top"]})
        self.assertEqual(set(res.views), {"axo", "top"})
        for v, png in res.views.items():
            with Image.open(io.BytesIO(png)) as im:
                self.assertEqual(im.size, res.sizes[v])
        self.assertTrue(res.qa["pass"], res.qa)
        self.assertEqual(res.qa["glb"]["triangles"], res.model.triangles)


FONTS = (str(ROOT / "assets" / "fonts" / "Inter-Bold.ttf"), str(ROOT / "assets" / "fonts" / "Inter-Regular.ttf"))


class LabelsTest(unittest.TestCase):
    def test_pretty_names_and_dims(self):
        from homish_enrich.cv3d.labels import pretty_dim, pretty_name
        self.assertEqual(pretty_name("MASTER BED RM."), "Master Bedroom")
        self.assertEqual(pretty_name("BED ROOM 2"), "Bedroom 2")
        self.assertEqual(pretty_name("BEDROOM-2"), "Bedroom 2")
        self.assertEqual(pretty_name("TOI."), "Toilet")
        self.assertEqual(pretty_name("M. BED"), "Master Bedroom")
        self.assertEqual(pretty_name("KITCHEN"), "Kitchen")
        self.assertEqual(pretty_name("BALC."), "Balcony")
        self.assertEqual(pretty_dim("12'0\"X14'0\""), "12'0\" × 14'0\"")
        self.assertEqual(pretty_dim("3'7\" WIDE"), "3'7\" wide")

    def test_labels_carry_kind_and_unnamed_rooms_get_a_generic_name(self):
        sc = two_room_scene()
        sc.texts = [t for t in sc.texts if t.id != "t2"]                     # toilet name not read
        sc.rooms[1].text_ids = []
        sc.rooms[1].kind = "room"
        model = build_model(sc, Options())
        by_room = {l.room_id: l for l in model.labels}
        self.assertEqual(by_room["r1"].kind, "bedroom")
        self.assertEqual(by_room["r1"].dim, "12'0\"X18'0\"")
        # r2 has no text: room_kinds calls it "other" -> no made-up name
        self.assertNotIn("r2", by_room)

    def test_visible_spot_moves_into_the_room(self):
        from homish_enrich.cv3d.labels import visible_spot
        m = np.zeros((100, 100), bool)
        m[20:80, 50:90] = True
        self.assertEqual(visible_spot(70, 50, m, 10), (70, 50))                # already well inside
        x, y = visible_spot(10, 50, m, 10)                                      # outside: nearest inside spot
        self.assertTrue(m[int(y), int(x)])
        self.assertGreaterEqual(x, 59)

    @unittest.skipUnless(Path(FONTS[0]).is_file(), "Inter fonts not present")
    def test_cards_do_not_overlap(self):
        from homish_enrich.cv3d.labels import Placed, draw_cards
        pil = Image.new("RGB", (600, 400), (240, 240, 240))
        boxes = draw_cards(pil, [Placed("Bedroom", "12'0\" × 14'0\"", "bedroom", 300, 200),
                                 Placed("Toilet", "6'0\" × 8'0\"", "toilet", 305, 205)], FONTS)
        (a0, a1, a2, a3), (b0, b1, b2, b3) = boxes
        self.assertTrue(a2 <= b0 or b2 <= a0 or a3 <= b1 or b3 <= a1)
        self.assertLess(np.asarray(pil).min(), 60)                              # dark text was drawn

    @unittest.skipUnless(Path(FONTS[0]).is_file(), "Inter fonts not present")
    def test_render_with_labels_and_badge(self):
        model = build_model(two_room_scene(), Options(), wall_height_ft=7.5)
        ro = RenderOptions(long_edge=360, supersample=1, shadow_map=512, fonts=FONTS, badge="3D VIEW",
                           badge_note="Illustrative")
        png, w, h, _ = render(model, View("axo", -30, 58), ro)
        plain = render(model, View("axo", -30, 58), RenderOptions(long_edge=360, supersample=1, shadow_map=512))
        self.assertNotEqual(png, plain[0])
        self.assertEqual((w, h), plain[1:3])


class StageTest(unittest.TestCase):
    """3D inside the real floor-plan stage: views + model in the bundle, cached, rebuilt from the stored
    scene when the 3D style changes (no second 2D redraw), and listed in the bundle's images_3d."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_cv import synthetic_prestige_plan
        from test_enrich import RECORD
        cls.plan_src, _ = synthetic_prestige_plan()
        cls.RECORD = RECORD

    def setUp(self):
        from homish_enrich import floorplans as fp_mod
        from homish_enrich.config import load_config
        self.fp_mod = fp_mod
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config()
        self.cfg.floorplans.update(prompt_version="fp-cv4", concurrency=1)
        self.cfg["floorplans_3d"].update(FAST)
        self._orig = fp_mod.download
        fp_mod.download = lambda url, retries=3: self.plan_src

    def tearDown(self):
        self.fp_mod.download = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_stage(self, rec=None):
        from homish_enrich.bundle import BundleWriter
        from homish_enrich.floorplans import FloorPlanStage
        from homish_enrich.manifest import Manifest
        rec = rec or copy.deepcopy(self.RECORD)
        writer = BundleWriter(self.tmp / "bundle")
        s = FloorPlanStage(self.cfg, rec, self.tmp / "work", Manifest(self.tmp / "work" / "enrich_manifest.json"),
                           writer=writer).run()
        return rec, s, writer

    def test_views_and_model_bundled_cached_and_rebuilt_from_scene(self):
        import homish_enrich.cv as cv_pkg
        from homish_enrich.bundle import BundleBuilder
        rec, s, writer = self.run_stage()
        img = rec["floor_plans"]["plans"][0]["images_2d"][0]
        r3 = img["homish"]["render_3d"]
        self.assertEqual([v["view"] for v in r3["views"]], ["axo", "top"])
        for v in r3["views"]:
            self.assertTrue(v["ref"].startswith("bundle:images/floorplans_3d/"), v["ref"])
            self.assertTrue(writer.exists(v["ref"]))
            with Image.open(writer.path(v["ref"])) as im:
                self.assertEqual(im.size, (v["width"], v["height"]))
        self.assertTrue(r3["model_ref"].startswith("bundle:models/floorplans/") and r3["model_ref"].endswith(".glb"))
        validate_glb(writer.path(r3["model_ref"]).read_bytes())
        self.assertTrue(list((self.tmp / "work" / "floorplans" / "scenes").glob("*.json")))

        # rerun: everything cached
        _, s2, _ = self.run_stage()
        self.assertEqual(s2["cached"], 1)

        # new 3D style: only 3D is rebuilt, from the stored scene - no download, no 2D redraw
        self.cfg["floorplans_3d"]["style_version"] = "fp3d-test2"
        self.fp_mod.download = lambda url, retries=3: (_ for _ in ()).throw(AssertionError("downloaded again"))
        orig_redraw = cv_pkg.redraw
        cv_pkg.redraw = lambda *a, **k: (_ for _ in ()).throw(AssertionError("2D redrawn"))
        try:
            rec3, s3, writer3 = self.run_stage()
        finally:
            cv_pkg.redraw = orig_redraw
        self.assertEqual(s3["cached"], 1)
        self.assertEqual(rec3["floor_plans"]["plans"][0]["images_2d"][0]["homish"]["render_3d"]["style_version"],
                         "fp3d-test2")

        # the bundle lists the 3D views (with the model) under images_3d
        manifest = BundleBuilder(rec3, writer3, "test", fetch=lambda *a, **k: b"").build()
        import json
        project = json.loads((self.tmp / "bundle" / "project.json").read_text(encoding="utf-8"))
        i3 = project["floor_plans"]["plans"][0]["images_3d"]
        self.assertEqual([x["view"] for x in i3], ["axo", "top"])
        self.assertTrue(all(x["model_url"].startswith("bundle:models/floorplans/") for x in i3))
        self.assertEqual(manifest["counts"]["floorplans"]["views_3d"], 2)
        paths = {f["path"]: f for f in manifest["files"]}
        glb = [p for p in paths if p.endswith(".glb")]
        self.assertEqual(len(glb), 1)
        self.assertEqual(paths[glb[0]]["content_type"], "model/gltf-binary")

    def test_3d_off_bundles_2d_only(self):
        self.cfg["floorplans_3d"]["enabled"] = False
        rec, _, writer = self.run_stage()
        h = rec["floor_plans"]["plans"][0]["images_2d"][0]["homish"]
        self.assertNotIn("render_3d", h)
        files = [p for p in (self.tmp / "bundle").rglob("*") if p.is_file()]
        self.assertEqual(len(files), 1)


if __name__ == "__main__":
    unittest.main()
