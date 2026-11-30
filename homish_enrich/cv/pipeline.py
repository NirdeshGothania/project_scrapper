"""
Orchestration: original image bytes -> scene -> PNG + SVG + deterministic QA (plan §2).

    res = redraw(src_bytes, ctx, cfg, builder="Prestige Group", brands=[...], debug=True)
    res.png, res.svg, res.scene, res.qa, res.spec, res.debug

Every stage is deterministic: the same input gives the same output, so there is no retry loop.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import cleanup, debug as dbg, fixtures as fx, layers, normalise, openings, rooms as rooms_mod
from . import scale as scale_mod, symbols, text as text_mod, walls as walls_mod
from .profiles import select_profile
from .qa import evaluate
from .render import render_png, render_svg
from .scene import Scene, TextBlock

ENGINE_VERSION = "cv-1"
log = logging.getLogger("homish_enrich.cv")


@dataclass
class CvResult:
    png: bytes
    svg: str
    scene: Scene
    qa: dict[str, Any]
    spec: dict[str, Any]
    width: int
    height: int
    profile: str
    seconds: float
    debug: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def model(self) -> str:
        return ENGINE_VERSION


def _fonts(cfg) -> tuple[str, str]:
    fp = cfg.floorplans
    return str(cfg.path(fp["info_strip_font"])), str(cfg.path(fp["info_strip_font_regular"]))


@dataclass
class _Detect:
    img: np.ndarray
    k: float
    lay: Any
    wmask: np.ndarray
    scene: Scene
    explained: np.ndarray
    fixture_ink: np.ndarray
    window_mask: np.ndarray
    junk: list
    wm: Any


# ---------------------------------------------------------------------------------------------- detection
def detect(src: bytes, ctx: dict, cfg, prof: dict, brands: list[str]) -> _Detect:
    c = {**cfg.cv, **(prof.get("cv") or {})}             # a profile may override fixtures / door_swings
    raw = normalise.decode(src)
    # canonical size: every pixel parameter (wall strokes, text height, room areas) means the same thing
    # on a 300 px thumbnail and a 1200 px scan
    raw, size_factor = normalise.canonical_size(raw, prof["normalise"].get("min_long_edge", 700),
                                                prof["normalise"].get("max_long_edge", 1000),
                                                prof["normalise"].get("target_long_edge", 900))
    n = prof["normalise"]
    angle = normalise.deskew_angle(raw, n["deskew_min_deg"], n["deskew_max_deg"])
    img = normalise.rotate(raw, angle)
    k = float(c["work_scale"])
    if n.get("deblock", True):
        img = normalise.deblock(img)                      # JPEG 8x8 block steps -> ramps (S0)
    work = normalise.upscale(normalise.denoise(img, n["denoise_h"]), k)
    H1, W1 = img.shape[:2]

    # S1 + S3
    lay = layers.split_layers(work, k, prof)
    # S7a text first: OCR on the original, so letters, dimensions and unit markers ("A") can never be
    # mistaken for walls - their pixels are taken out of the wall layer
    reads = text_mod.read_all(img, None, prof)
    groups = text_mod.group_readings(reads)
    text_mask = np.zeros_like(lay.dark)
    for g in groups:
        x0, y0, x1, y1 = g.box
        cv2.rectangle(text_mask, (int((x0 - 0.5) * k), int((y0 - 0.5) * k)),
                      (int((x1 + 0.5) * k), int((y1 + 0.5) * k)), 1, -1)
    wmask, winfo = walls_mod.wall_mask((lay.dark & (1 - text_mask)).astype(np.uint8), k, prof)
    winfo["source_scale"] = round(size_factor, 3)
    walls, vinfo = walls_mod.vectorise(wmask, k, prof)
    if prof["walls"].get("subpixel", True):
        vinfo.update(walls_mod.refine_subpixel(walls, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    pbox = cleanup.plan_bbox(walls, (H1, W1))
    if pbox:
        walls = [w for w in walls if pbox[0] <= (w.x0 + w.x1) / 2 <= pbox[2] and pbox[1] <= (w.y0 + w.y1) / 2 <= pbox[3]]
    # S2
    banners = cleanup.banner_boxes(lay.banner, k)
    wm = cleanup.watermark_mask(img, prof["junk"].get("watermark_template", ""))
    # S4 / S5
    win_mask = lay.window.copy()
    if pbox:
        x0, y0, x1, y1 = (int(v * k) for v in pbox)
        keep = np.zeros_like(win_mask)
        keep[y0:y1, x0:x1] = 1
        win_mask &= keep
    windows = openings.find_windows(win_mask, walls, k, prof)
    wall_r = walls_mod.rasterize(walls, wmask.shape, scale=k)
    win_r = walls_mod.rasterize(windows, wmask.shape, scale=k)
    barrier = (wall_r | wmask | win_r | win_mask).astype(np.uint8)
    gmin, gmax = openings.gap_limits(walls, prof)
    near_walls = cv2.dilate(wmask, np.ones((int(k) | 1,) * 2, np.uint8))
    thin_ink = (lay.thin & (1 - near_walls)).astype(np.uint8)
    # gaps up to window length; a gap crossed by thin glazing lines is a window (styles that draw
    # windows in grey line work rather than blue), the rest are doors / openings up to door width
    gaps = openings.find_door_gaps(barrier, walls, k, gmin, gmax * prof["openings"].get("window_max_x_door", 2.5))
    glazed, doors = openings.split_glazing(gaps, lay.thin.astype(np.uint8), k, gmax)
    if glazed:
        windows = windows + glazed
        win_r = walls_mod.rasterize(windows, wmask.shape, scale=k)
        barrier = (barrier | win_r).astype(np.uint8)
    if c["door_swings"] != "none":
        openings.detect_swings(doors, thin_ink, k, prof["openings"]["arc_min_coverage"])
    # S6
    door_r = walls_mod.rasterize(doors, wmask.shape, scale=k)
    roommap = rooms_mod.segment((barrier | door_r).astype(np.uint8), lay.thin, k, prof)

    # S7 text
    text_mod.add_rotated_readings(img, groups)
    text_mod.add_crop_readings(img, groups, binarised=prof["text"].get("binarised_vote", False))
    if prof["text"].get("recover_missing", True):
        text_ink = (lay.thin & (1 - cv2.dilate(wmask, np.ones((int(2 * k) | 1,) * 2, np.uint8)))).astype(np.uint8)
        if pbox:
            keep = np.zeros_like(text_ink)
            keep[int(pbox[1] * k):int(pbox[3] * k), int(pbox[0] * k):int(pbox[2] * k)] = 1
            text_ink &= keep
        groups += text_mod.recover_missing(img, text_ink, k, groups, prof)
    groups = text_mod.classify(groups, pbox, prof, brands)
    for b in banners:                                     # text on the banner is junk too
        for g in groups:
            if b[0] <= g.cx <= b[2] and b[1] <= g.cy <= b[3]:
                g.kind = "junk"
    north = symbols.north_from_text(groups)
    junk_boxes = [g.box for g in groups if g.kind == "junk"] + banners
    removed = sorted({" ".join(r.text for r in g.readings[:1]) for g in groups if g.kind == "junk"})
    texts = _blocks(text_mod.pair(groups), roommap)
    # a room label outside every room: its room leaks to the outside - close it around the label
    seg_barrier = (barrier | door_r).astype(np.uint8)
    for t in texts:
        if t.room_id is None and t.label and t.label_box \
                and not any(w in t.label.upper() for w in rooms_mod.OUTDOOR):
            b = t.label_box
            t.room_id = rooms_mod.recover(roommap, seg_barrier, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    noise =[g for g in groups if g.kind == "noise" and max((r.conf for r in g.readings), default=0)
             >= prof["text"]["noise_conf"] and g.support == 0 and _inside_room(g, roommap)]
    for i, g in enumerate(noise):                          # confidently read but unparseable -> unread
        texts.append(TextBlock(id=f"u{i + 1}", label_box=list(g.box), label_raw=[r.text for r in g.readings],
                               room_id=roommap.at(g.cx, g.cy), flags=["unread"]))

    rooms = [r for r in roommap.rooms]
    for r in rooms:
        r.text_ids = [t.id for t in texts if t.room_id == r.id and (t.label or t.dim)]
    label_of = {t.id: t.label for t in texts}
    rooms_mod.classify(rooms, lambda tid: label_of.get(tid))

    # S10 scale + dimension choice
    wbox = _walls_box(walls) or pbox
    bounds = scale_mod.plan_bounds(max(wbox[2] - wbox[0], wbox[3] - wbox[1])) if wbox else None
    px_per_ft, weak_ppf = _resolve_dims(texts, [r for r in rooms if r.kind != "drop"],
                                        cfg.qa_cv["dim_scale_tolerance"], bounds)
    # unlabelled regions too small to be a room (wardrobe niches, ducts, closets) need no label
    closet_max = (25.0 * px_per_ft ** 2) if px_per_ft else \
        0.3 * min([r.area_px for r in rooms if r.kind == "room"] or [0])
    wb = _walls_box(walls)
    for r in rooms:
        if r.kind in ("unlabelled", "passage") and r.area_px < closet_max:
            r.kind = "closet"
        elif r.kind == "drop" and r.area_px < closet_max and wb and _centre_in(r.polygon, wb):
            # a niche inside the plan that touches the outside through a small gap (side-table corner
            # against a window): part of the unit, gets a floor
            r.kind = "closet"
    dropped = {r.id for r in rooms if r.kind == "drop"}
    rooms = [r for r in rooms if r.kind != "drop"]
    for t in texts:
        if t.room_id in dropped:
            t.room_id = None

    # S9 symbols
    ent_mask = lay.entrance.copy()
    if pbox:
        keep = np.zeros_like(ent_mask)
        m = 0.15 * max(pbox[2] - pbox[0], pbox[3] - pbox[1])
        keep[max(0, int((pbox[1] - m) * k)):int((pbox[3] + m) * k), max(0, int((pbox[0] - m) * k)):int((pbox[2] + m) * k)] = 1
        ent_mask &= keep
    syms = []
    ent = symbols.entrance(ent_mask, k)
    if ent:
        syms.append(ent)
        ex = sum(p[0] for p in ent.polygon) / 3
        ey = sum(p[1] for p in ent.polygon) / 3
        if doors:
            dn = min(doors, key=lambda d: math.hypot((d.x0 + d.x1) / 2 - ex, (d.y0 + d.y1) / 2 - ey))
            if math.hypot((dn.x0 + dn.x1) / 2 - ex, (dn.y0 + dn.y1) / 2 - ey) < 4 * max(dn.width, 1):
                dn.entrance = True
    shaft_ink = (lay.thin | lay.dark).astype(np.uint8)
    # closed closets with both diagonals drawn are shafts / ducts (box with an X)
    for r in rooms:
        if r.kind != "closet":
            continue
        x0, y0, x1, y1 = scale_mod.poly_box(r.polygon)
        found = symbols.shafts([(int(x0 * k), int(y0 * k), int((x1 - x0) * k), int((y1 - y0) * k), 0)], shaft_ink, k)
        if found:
            r.kind = "shaft"
    if north:
        syms.append(north)
    if c["door_swings"] == "inferred":
        room_label = {r.id: " ".join(label_of.get(t) or "" for t in r.text_ids) for r in rooms}
        openings.infer_swings(doors, roommap.at, lambda rid: room_label.get(rid))

    # S8 fixtures
    text_r = np.zeros_like(wmask)
    for t in texts:
        for b in (t.label_box, t.dim_box):
            if b:
                cv2.rectangle(text_r, (int((b[0] - 1) * k), int((b[1] - 1) * k)), (int((b[2] + 1) * k), int((b[3] + 1) * k)), 1, -1)
    for b in junk_boxes:
        cv2.rectangle(text_r, (int((b[0] - 1) * k), int((b[1] - 1) * k)), (int((b[2] + 1) * k), int((b[3] + 1) * k)), 1, -1)
    door_zone = np.zeros_like(wmask)
    for d in doors:
        if d.detected and d.hinge:
            r_ = d.width * 1.15
            hx, hy = d.hinge
            cv2.circle(door_zone, (int(hx * k), int(hy * k)), int(r_ * k), 1, -1)
    excl = cv2.dilate((wmask | win_r | win_mask).astype(np.uint8), np.ones((int(1.5 * k) | 1,) * 2, np.uint8))
    ink = ((lay.thin | lay.furniture) & (1 - excl) & (1 - text_r) & (1 - door_zone)).astype(np.uint8)
    fixture_list, fixture_ink = [], np.zeros_like(wmask)
    ppf = px_per_ft or weak_ppf or _fallback_scale(rooms, ctx, bounds, walls)
    if c["fixtures"] == "icons":
        from .furnish import furnish
        gray1x = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        from .templates import load as load_templates
        tpl_dir = cfg.path(c["profiles_dir"]) / "templates" / prof["name"]
        tpls = load_templates(tpl_dir) if c.get("templates", True) else []
        fixture_list, fixture_ink = furnish(rooms, roommap, texts, ink, gray1x, door_zone, k, ppf, prof,
                                            decor=c.get("decor", True), barrier=barrier, templates=tpls,
                                            openings=[*doors, *windows],
                                            expected_bedrooms=(ctx or {}).get("bedrooms"))
        # S8b placement solver: snap to walls, keep inside the room and clear of doors, no collisions
        from .refine import refine
        fixture_list = refine(fixture_list, rooms, doors, walls, ppf)
        # the furniture ink inside rooms is explained by the icons that stand for it
        fixture_ink = (fixture_ink | (ink & (roommap.labels > 0))).astype(np.uint8)
    elif c["fixtures"] == "trace":
        fixture_list, fixture_ink = fx.extract(ink, rooms, roommap, k, prof)

    # what the redraw explains (for the coverage metric)
    sym_r = np.zeros_like(wmask)
    for s in syms:
        cv2.fillPoly(sym_r, [np.array([[p[0] * k, p[1] * k] for p in s.polygon], np.int32)], 1)
    explained = (wall_r | wmask | win_r | win_mask | text_r | fixture_ink | sym_r | door_zone
                 | lay.thin * 0).astype(np.uint8)
    explained = cv2.dilate(explained, np.ones((int(2 * k) | 1,) * 2, np.uint8))
    if pbox is not None:                                   # everything outside the plan is junk by design
        outside = np.ones_like(explained)
        outside[int(pbox[1] * k):int(pbox[3] * k), int(pbox[0] * k):int(pbox[2] * k)] = 0
        explained |= outside

    scene = Scene(width=float(W1), height=float(H1), engine_version=ENGINE_VERSION, profile=prof["name"],
                  deskew_deg=round(angle, 3), plan_bbox=pbox, px_per_ft=px_per_ft, walls=walls,
                  windows=windows, doors=doors, rooms=rooms, texts=texts, fixtures=fixture_list, symbols=syms,
                  removed_text=removed,
                  metrics={**winfo, **vinfo, "door_gap_px": [round(gmin, 1), round(gmax, 1)],
                           "render_px_per_ft": round(ppf, 3), "fixtures": len(fixture_list),
                           "doors": len(doors), "doors_detected": sum(d.detected for d in doors),
                           "windows": len(windows), "unknown_share": round(lay.unknown_share, 4)})
    return _Detect(img=img, k=k, lay=lay, wmask=wmask, scene=scene, explained=explained, fixture_ink=fixture_ink,
                   window_mask=(win_r | win_mask).astype(np.uint8), junk=junk_boxes, wm=wm)


def _walls_box(walls):
    big = [w for w in walls if w.kind in ("outer", "inner")]
    if not big:
        return None
    return min(w.x0 for w in big), min(w.y0 for w in big), max(w.x1 for w in big), max(w.y1 for w in big)


def _centre_in(poly, box) -> bool:
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    return box[0] < cx < box[2] and box[1] < cy < box[3]


def _fallback_scale(rooms, ctx: dict, bounds, walls) -> float:
    """px/ft for drawing when no set of dimensions agreed: the listing's area against the drawn room floors,
    kept inside the plausible range for the plan's size; else the wall thickness."""
    floor = sum(r.area_px for r in rooms if r.kind not in ("outdoor", "shaft", "drop"))
    s = scale_mod.from_area(floor, (ctx or {}).get("area_sqft"), (ctx or {}).get("area_type"))
    if s is None:
        s = _scale_from_walls(walls)
    if bounds:
        s = min(max(s, bounds[0]), bounds[1])
    return s


def _scale_from_walls(walls) -> float:
    """Fallback px/ft when no dimension set the scale: a typical inner wall is 4.5" (0.375 ft)."""
    inner = [w.thickness for w in walls if w.kind == "inner" and max(w.x1 - w.x0, w.y1 - w.y0) > 2 * w.thickness]
    t = float(np.median(inner)) if inner else 4.0
    return max(4.0, t / 0.375)


def _inside_room(g, roommap) -> bool:
    return roommap.at(g.cx, g.cy) is not None


def _room_for(box, roommap) -> str | None:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rid = roommap.at(cx, cy)
    if rid:
        return rid
    # the centre may sit on a thin barrier line: probe only a little around it, never into a neighbour
    w, h = box[2] - box[0], box[3] - box[1]
    for dx, dy in ((0, h / 2), (0, -h / 2), (w / 4, 0), (-w / 4, 0)):
        rid = roommap.at(cx + dx, cy + dy)
        if rid:
            return rid
    return None


def _blocks(pairs, roommap) -> list[TextBlock]:
    out = []
    for i, (lab, dim) in enumerate(pairs):
        t = TextBlock(id=f"t{i + 1}")
        if lab:
            t.label, t.label_box, t.label_conf = lab.label, [round(v, 2) for v in lab.box], round(min(1.0, lab.label_conf), 3)
            t.label_raw = [r.text for r in lab.readings]
            t.vertical = lab.vertical
            t.rotation = lab.rotation
        if dim:
            t.dim_box = [round(v, 2) for v in dim.box]
            t.dim_raw = [r.text for r in dim.readings]
            t.vertical = t.vertical or dim.vertical
            if dim.vertical and not (lab and lab.vertical):
                t.rotation = dim.rotation
            t._cands = dim.dim_cands                            # resolved by _resolve_dims
        t.room_id = _room_for(t.box(), roommap)
        out.append(t)
    return out


def _resolve_dims(texts: list[TextBlock], rooms, tol: float, bounds=None) -> tuple[float | None, float | None]:
    """S10: plan scale from unambiguous rooms, then the best reading of every dimension.
    Returns (scale, weak): the scale agreed by >= 2 rooms (or None), and the scale of rooms whose written
    shape matches the drawn one (for drawing when no two rooms agree)."""
    by_room = {r.id: r for r in rooms}
    counts: dict[str, int] = {}
    for t in texts:
        if t.room_id:
            counts[t.room_id] = counts.get(t.room_id, 0) + 1

    def geom(t):
        r = by_room.get(t.room_id)
        if not r or counts.get(t.room_id, 0) != 1 or scale_mod.rect_fill(r.polygon) < 0.8:
            return None
        x0, y0, x1, y1 = scale_mod.poly_box(r.polygon)
        return x1 - x0, y1 - y0
    samples, owners = [], []
    for t in texts:
        cands = getattr(t, "_cands", None)
        g = geom(t)
        if cands and g and cands[0][0].b is not None and scale_mod.plausible_dim(cands[0][0], t.label):
            samples.append((cands[0][0], g[0], g[1]))
            owners.append(t)
    s, inliers = scale_mod.solve(samples, tol, bounds)
    # one room can't set the scale for checking dimensions; but a room whose written shape matches its
    # drawn one closely is the best scale there is for drawing furniture (kept as the weak estimate)
    good = [scale_mod.estimate(d, w, h) for d, w, h in samples if scale_mod.ratio_error(d, w, h) <= 0.05]
    good = [e for e in good if e and (bounds is None or bounds[0] <= e <= bounds[1])]
    weak = float(np.median(good)) if good else None
    if s is not None and len(inliers) < 2:
        s = None
    for t in texts:
        cands = getattr(t, "_cands", None)
        if not cands:
            continue
        g = geom(t)
        scored = []
        for d, v in cands:
            f, err = 1.0, None
            if g:
                if s:
                    err = scale_mod.scale_error(d, g[0], g[1], s)
                    f = math.exp(-((err / tol) ** 2) / 2)
                elif d.b is not None:
                    err = scale_mod.ratio_error(d, g[0], g[1])
                    f = math.exp(-((err / 0.2) ** 2) / 2)
            if d.b is not None and not scale_mod.plausible_dim(d, t.label):
                f *= 0.05                                    # a 39'3" toilet: an OCR misread
            scored.append((v * max(f, 0.02), v, d, err))
        scored.sort(key=lambda x: -x[0])
        best = scored[0]
        t.dim = best[2].text()
        t.dim_conf = round(min(1.0, best[1]), 3)
        t.dim_alternatives = [x[2].text() for x in scored[1:4]]
        if best[3] is not None and s and best[3] > tol and best[2].b is not None:
            # the geometry is there to catch misreads; a unanimous reading that disagrees with its
            # region usually means the region is not the room (open wardrobe niche) - noted, not blocking
            t.flags.append("dimension_geometry_mismatch" if t.dim_conf < 0.85 else "dimension_region_differs")
        if len(scored) > 1 and scored[1][0] >= 0.75 * best[0] and scored[1][2].text() != t.dim:
            t.flags.append("ambiguous_dimension")
        del t._cands
    return (round(s, 3) if s else None), weak


# ---------------------------------------------------------------------------------------------- public API
def redraw(src: bytes, ctx: dict, cfg, builder: str | None = None, brands: list[str] | None = None,
           debug: bool = False) -> CvResult:
    t0 = time.time()
    c = cfg.cv
    img_for_profile = normalise.decode(src)
    prof = select_profile(builder, img_for_profile, cfg.path(c["profiles_dir"]), forced=c.get("profile") or None)
    det = detect(src, ctx, cfg, prof, brands or [])
    scene = det.scene
    if scene.metrics.get("wall_iou", 0) < cfg.qa_cv["min_wall_iou"] and c.get("fallback_mode_b", True):
        scene.mode = "raster"
    raster = None
    if scene.mode == "raster":
        raster = {"k": det.k, "walls": det.wmask, "windows": det.window_mask}
    fonts = _fonts(cfg)
    tex = c.get("floor_texture", True)
    png, w, h = render_png(scene, fonts, cfg.floorplans["max_long_edge"], c["render_supersample"], raster=raster,
                           textures=tex)
    svg = render_svg(scene, fonts, cfg.floorplans["max_long_edge"], textures=tex)
    qa = evaluate(scene, ctx, cfg, png, wall_mask=det.wmask, dark=det.lay.dark, explained=det.explained, k=det.k,
                  brands=brands, unknown_share=det.lay.unknown_share)
    scene.metrics.update(qa["metrics"])
    images = {}
    if debug:
        images = {
            "00_input": det.img,
            "01_layers": cv2.resize(layers.layer_overlay(det.lay, det.wmask), None, fx=0.5, fy=0.5,
                                    interpolation=cv2.INTER_AREA),
            "02_cleaned": cleanup.cleaned_image(det.img, det.junk, det.wm),
            "03_walls": dbg.walls(det.img, scene),
            "04_openings": dbg.openings(det.img, scene),
            "05_rooms": dbg.rooms(det.img, scene),
            "06_text": dbg.text(det.img, scene),
            "07_render": cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR),
            "08_diff": dbg.diff(scene, det.wmask, det.k),
        }
    return CvResult(png=png, svg=svg, scene=scene, qa=qa, spec=qa["spec"], width=w, height=h, profile=prof["name"],
                    seconds=round(time.time() - t0, 2), debug=images)


def rerender(scene: Scene, ctx: dict, cfg, src: bytes | None = None, brands: list[str] | None = None) -> CvResult:
    """Render an edited scene.json (review flow). Detection is not re-run; text the reviewer marked
    verified (or a scene with "reviewed": true) is trusted. Mode B needs the source for its masks."""
    t0 = time.time()
    c = cfg.cv
    raster = None
    if scene.mode == "raster" and src is not None:
        prof = select_profile(None, None, cfg.path(c["profiles_dir"]), forced=scene.profile)
        det = detect(src, ctx, cfg, prof, brands or [])
        raster = {"k": det.k, "walls": det.wmask, "windows": det.window_mask}
    elif scene.mode == "raster":
        scene.mode = "vector"
    fonts = _fonts(cfg)
    tex = c.get("floor_texture", True)
    png, w, h = render_png(scene, fonts, cfg.floorplans["max_long_edge"], c["render_supersample"], raster=raster,
                           textures=tex)
    svg = render_svg(scene, fonts, cfg.floorplans["max_long_edge"], textures=tex)
    qa = evaluate(scene, ctx, cfg, png, brands=brands)
    return CvResult(png=png, svg=svg, scene=scene, qa=qa, spec=qa["spec"], width=w, height=h,
                    profile=scene.profile, seconds=round(time.time() - t0, 2))
