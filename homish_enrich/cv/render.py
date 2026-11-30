"""
S11 Render: scene.json -> PNG (house style) + SVG.

PNG is drawn with Pillow at `supersample` x and downscaled with LANCZOS (Pillow polygons are not
antialiased; supersampling fixes that without a Cairo dependency). The SVG is written as plain
strings from the same geometry and text layout, so both always match. Layer order:

  white -> room floors (+ subtle floor texture per room type) -> balcony / utility floors + railing
  border -> shafts (box + X) -> furniture icons -> windows -> walls -> doors -> text -> entrance / north
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw

from . import icons as icon_lib
from .scene import Scene

STYLE = {
    "bg": (255, 255, 255),
    "floor": (242, 242, 240),                 # #F2F2F0
    "outdoor": (246, 246, 244),
    "railing": (160, 160, 160),
    "service": (244, 244, 242),
    "texture": (233, 233, 230),
    "deck": (232, 232, 229),
    "wall": (43, 43, 43),                     # #2B2B2B
    "window": (165, 165, 165),
    "door": (18, 185, 129),                   # #12B981
    "fixture_fill": (230, 230, 228),
    "fixture_line": (176, 176, 176),
    "label": (51, 51, 51),
    "dim": (72, 72, 72),
    "entrance": (220, 38, 38),
    "shaft": (236, 236, 234),
    "shaft_line": (150, 150, 150),
}
FONT_STACK = "Inter, 'Segoe UI', Arial, Helvetica, sans-serif"


def _hex(c) -> str:
    return "#%02X%02X%02X" % tuple(c)


@dataclass
class Frame:
    ox: float
    oy: float
    R: float
    W: int
    H: int

    def p(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.ox) * self.R, (y - self.oy) * self.R


def content_bbox(scene: Scene) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for w in scene.walls:
        xs += [w.x0, w.x1]
        ys += [w.y0, w.y1]
    for r in scene.rooms:
        if r.kind != "drop":
            xs += [p[0] for p in r.polygon]
            ys += [p[1] for p in r.polygon]
    for t in scene.texts:
        b = t.box()
        if b:
            xs += [b[0], b[2]]
            ys += [b[1], b[3]]
    for s in scene.symbols:
        xs += [p[0] for p in s.polygon]
        ys += [p[1] for p in s.polygon]
    if not xs:
        return 0.0, 0.0, scene.width, scene.height
    return min(xs), min(ys), max(xs), max(ys)


def make_frame(scene: Scene, max_long_edge: int, margin_pct: float = 0.05) -> Frame:
    x0, y0, x1, y1 = content_bbox(scene)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    m = margin_pct * max(w, h)
    R = max_long_edge / (max(w, h) + 2 * m)
    W, H = int(round((w + 2 * m) * R)), int(round((h + 2 * m) * R))
    return Frame(x0 - m, y0 - m, R, W, H)


def scene_ppf(scene: Scene) -> float:
    return float(scene.px_per_ft or scene.metrics.get("render_px_per_ft") or 10.0)


def inner_wall_px(scene: Scene) -> float:
    inner = [w.thickness for w in scene.walls if w.kind == "inner" and max(w.x1 - w.x0, w.y1 - w.y0) > 2 * w.thickness]
    allw = [w.thickness for w in scene.walls]
    return float(np.median(inner)) if inner else (float(np.median(allw)) if allw else 4.0)


def room_kinds(scene: Scene) -> dict[str, str]:
    """room id -> furnishing type (bedroom / toilet / kitchen / living / ... ) from its labels."""
    from .furnish import room_type
    out = {}
    for r in scene.rooms:
        labels = [scene.text(t).label for t in r.text_ids if scene.text(t) and scene.text(t).label]
        kinds = [room_type(l) for l in labels]
        if r.kind == "outdoor" or "balcony" in kinds:
            out[r.id] = "balcony"
        elif r.kind == "service" or "utility" in kinds:
            out[r.id] = "utility"
        elif r.kind == "shaft":
            out[r.id] = "shaft"
        elif kinds:
            out[r.id] = kinds[0] if len(set(kinds)) == 1 else "living"
        else:
            out[r.id] = "other"
    return out


# drawing order of furniture: floor-level first, items that sit ON others (sink on a counter) last
Z_ORDER = {"rug": 0, "counter": 1, "vanity": 1, "shower": 1, "bathtub": 1}
Z_ON_TOP = {"sink": 3, "hob": 3, "basin": 3, "plant": 4}


def fixtures_in_order(fixtures):
    return sorted(fixtures, key=lambda f: Z_ON_TOP.get(f.icon, Z_ORDER.get(f.icon, 2)))


TEXTURE_KINDS = {"bedroom": "planks", "servant": "planks", "study": "planks", "toilet": "tiles", "kitchen": "tiles",
           "utility": "tiles", "balcony": "deck"}


# ---------------------------------------------------------------------------------------------- text layout
@dataclass
class TextDraw:
    text: str
    x: float
    y: float
    size: float
    bold: bool
    vertical: bool
    rotation: str = "ccw"


def _font(fonts, bold: bool, size: float):
    from ..watermark import _font as wm_font
    return wm_font(fonts[0] if bold else fonts[1], bold, max(6, int(round(size))))


def _text_w(font, text: str) -> float:
    l, _, r, _ = font.getbbox(text)
    return r - l


def layout_text(scene: Scene, fr: Frame, fonts: tuple[str, str], scale: float = 1.0) -> list[TextDraw]:
    try:
        from shapely.geometry import Polygon, box as sbox
        from shapely.ops import polylabel
    except ImportError:                                  # pragma: no cover
        Polygon = None
    lab_h = [t.label_box[3] - t.label_box[1] for t in scene.texts if t.label and t.label_box and not t.vertical]
    dim_h = [t.dim_box[3] - t.dim_box[1] for t in scene.texts if t.dim and t.dim_box and not t.vertical]
    lab_h = float(np.median(lab_h)) if lab_h else 10.0
    dim_h = float(np.median(dim_h)) if dim_h else lab_h
    size_label = 0.9 * lab_h * fr.R
    size_dim = 0.86 * min(dim_h, lab_h * 1.05) * fr.R
    plans: list[tuple[list, list, list, float, float, bool, str]] = []
    for t in scene.texts:
        if not (t.label or t.dim):
            continue
        lines = []
        if t.label:
            lines.append((t.label.upper(), True, t.label_box))
        if t.dim:
            lines.append((t.dim.upper(), False, t.dim_box))
        room = scene.room(t.room_id)
        sizes = [size_label if lab else size_dim for _, lab, _ in lines]
        widths = [_text_w(_font(fonts, False, s * scale), txt) / scale for (txt, _, _), s in zip(lines, sizes)]
        if room and room.polygon:
            xs, ys = [p[0] for p in room.polygon], [p[1] for p in room.polygon]
            avail = ((max(ys) - min(ys)) if t.vertical else (max(xs) - min(xs))) * fr.R * 0.92
            f = max(0.6, min(1.0, avail / max(1e-6, max(widths))))
            sizes = [s * f for s in sizes]
            widths = [w * f for w in widths]
        b0 = lines[0][2] or t.box()
        cx, cy = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2
        X, Y = fr.p(cx, cy)
        gap = 1.2 * sizes[0]
        total = gap * (len(lines) - 1)
        rot = getattr(t, "rotation", "ccw") or "ccw"
        if t.vertical:
            # text reading top->bottom ("cw") puts the next line to the LEFT, bottom->top to the right
            step = -gap if rot == "cw" else gap
            positions = [(X + i * step, Y) for i in range(len(lines))]
            if len(lines) == 2 and lines[1][2] and lines[1][2] is not lines[0][2]:
                dx, dy = fr.p((lines[1][2][0] + lines[1][2][2]) / 2, (lines[1][2][1] + lines[1][2][3]) / 2)
                if abs(dx - X) >= 0.8 * gap:                   # the dimension's own column
                    positions[1] = (dx, Y)
        else:
            positions = [(X, Y + i * gap) for i in range(len(lines))]
            if len(lines) == 2 and lines[1][2]:
                _, dy = fr.p(0, (lines[1][2][1] + lines[1][2][3]) / 2)
                positions[1] = (X, min(max(dy, Y + gap), Y + 1.8 * gap))
        original = list(positions)
        if room and room.polygon and len(room.polygon) >= 3 and Polygon is not None and not t.vertical:
            poly = Polygon(room.polygon)
            if poly.is_valid and poly.area > 0:
                half_w = max(widths) / 2 / fr.R
                bx = (cx - half_w, cy - sizes[0] / 2 / fr.R, cx + half_w, cy + (total + sizes[0] / 2) / fr.R)
                if not poly.buffer(1.0).contains(sbox(*bx)):
                    pl = polylabel(poly, tolerance=0.5)
                    nx, ny = fr.p(pl.x, pl.y)
                    shift = (nx - positions[0][0], ny - total / 2 - positions[0][1])
                    positions = [(px + shift[0], py + shift[1]) for px, py in positions]
        plans.append(([(txt, lab, s) for (txt, lab, _), s in zip(lines, sizes)], original, positions,
                      max(widths), total + sizes[0], t.vertical, rot))

    def rect(pos, w, h, vertical):
        xs = [p[0] for p in pos]
        ys = [p[1] for p in pos]
        if vertical:
            return (min(xs) - h / 2, ys[0] - w / 2, max(xs) + h / 2, ys[0] + w / 2)
        return (xs[0] - w / 2, min(ys) - h / 2, xs[0] + w / 2, max(ys) + h / 2)

    def hit(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    originals = [rect(o, w, sz[0][2] * 1.1, v) for sz, o, _, w, _, v, _ in plans]
    out: list[TextDraw] = []
    placed: list[tuple] = []
    for i, (lines_sz, original, moved, w, h, vertical, rot) in enumerate(plans):
        pos = moved
        if moved != original:
            r = rect(moved, w, lines_sz[0][2] * 1.1, vertical)
            if any(hit(r, o) for j, o in enumerate(originals) if j != i) or any(hit(r, o) for o in placed):
                pos = original
        placed.append(rect(pos, w, lines_sz[0][2] * 1.1, vertical))
        for (txt, lab, s), (px, py) in zip(lines_sz, pos):
            out.append(TextDraw(txt, px, py, s, lab, vertical, rot))
    return out


# ---------------------------------------------------------------------------------------------- doors
def _door_geometry(d):
    """(hinge, radius, closed-angle, open-angle, arc start, arc end), angles clockwise from +x."""
    if not d.hinge or not d.swing:
        return None
    hx, hy = d.hinge
    if d.orient == "h":
        along = 1 if abs(hx - d.x0) <= abs(hx - d.x1) else -1
        a_closed = 0 if along > 0 else 180
        a_open = 90 if d.swing > 0 else 270
    else:
        along = 1 if abs(hy - d.y0) <= abs(hy - d.y1) else -1
        a_closed = 90 if along > 0 else 270
        a_open = 0 if d.swing > 0 else 180
    s, e = sorted((a_closed, a_open))
    if e - s > 180:
        s, e = e, s + 360
    return (hx, hy), d.width, a_closed, a_open, s, e


# ---------------------------------------------------------------------------------------------- textures
def _texture_lines(kind: str, poly, ppf: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Floor-finish hatch for a room type (hatch.py, PAT semantics), already clipped to the room.
    Planks run along the room's long side, deck boards across a balcony's long side, and tiles are set
    out from the room's corner, the way a floor is laid."""
    from .hatch import floor_pattern_for, hatch
    pat = floor_pattern_for(kind)
    if not pat:
        return []
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    wide = (max(xs) - min(xs)) >= (max(ys) - min(ys))
    angle = 0.0
    if pat == "HM-PLANK" and not wide:
        angle = 90.0
    elif pat == "HM-DECK" and wide:
        angle = 90.0
    return hatch(pat, poly, ppf, angle=angle, origin=(min(xs), min(ys)))


def _clip_lines(lines, poly):
    try:
        from shapely.geometry import LineString, Polygon
    except ImportError:                                  # pragma: no cover
        return lines
    P = Polygon(poly).buffer(0)
    if P.is_empty:
        return []
    out = []
    for a, b in lines:
        g = P.intersection(LineString([a, b]))
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "LineString" and part.length > 0:
                cs = list(part.coords)
                out.append((cs[0], cs[-1]))
    return out


# ---------------------------------------------------------------------------------------------- PNG
def render_png(scene: Scene, fonts: tuple[str, str], max_long_edge: int = 2048, supersample: int = 3,
               raster: dict | None = None, textures: bool = True) -> tuple[bytes, int, int]:
    fr0 = make_frame(scene, max_long_edge)
    ss = max(1, int(supersample))
    fr = Frame(fr0.ox, fr0.oy, fr0.R * ss, fr0.W * ss, fr0.H * ss)
    img = Image.new("RGB", (fr.W, fr.H), STYLE["bg"])
    d = ImageDraw.Draw(img)
    unit = ss * max_long_edge / 2048.0                     # style widths are given for a 2048 px image
    lw = max(1, int(round(1.1 * unit)))
    ppf = scene_ppf(scene)
    kinds = room_kinds(scene)
    rail_w = max(1, int(round(max(0.3 * inner_wall_px(scene) * fr.R, 2.2 * unit))))

    # interior floors get a floor-coloured outline first: it closes the hairline gaps that thin
    # partitions and furniture-closed niches leave between regions (walls are drawn on top later)
    seam = max(1, int(round(1.6 * fr.R)))
    for r in scene.rooms:
        if r.kind != "drop" and len(r.polygon) >= 3 and kinds.get(r.id) not in ("balcony", "utility", "shaft"):
            pts = [fr.p(*p) for p in r.polygon]
            d.line(pts + [pts[0]], fill=STYLE["floor"], width=seam, joint="curve")
    for r in scene.rooms:
        if r.kind == "drop" or len(r.polygon) < 3:
            continue
        pts = [fr.p(*p) for p in r.polygon]
        kind = kinds.get(r.id)
        fill = STYLE["outdoor"] if kind == "balcony" else STYLE["service"] if kind == "utility" else \
            STYLE["shaft"] if kind == "shaft" else STYLE["floor"]
        d.polygon(pts, fill=fill)
        if textures and kind in TEXTURE_KINDS:
            col = STYLE["deck"] if kind == "balcony" else STYLE["texture"]
            for a, b in _texture_lines(kind, r.polygon, ppf):
                d.line([fr.p(*a), fr.p(*b)], fill=col, width=max(1, int(round(0.9 * unit))))
    # railings: balcony / utility edges (walls drawn later cover the parts that are real walls)
    for r in scene.rooms:
        if kinds.get(r.id) in ("balcony", "utility") and len(r.polygon) >= 3:
            pts = [fr.p(*p) for p in r.polygon]
            d.line(pts + [pts[0]], fill=STYLE["railing"], width=rail_w, joint="curve")
            d.line(pts + [pts[0]], fill=STYLE["outdoor"], width=max(1, rail_w // 3), joint="curve")
    for r in scene.rooms:
        if kinds.get(r.id) == "shaft" and len(r.polygon) >= 3:
            _draw_shaft(d, [fr.p(*p) for p in r.polygon], lw)

    if raster is not None:
        _paint_masks(img, fr, raster)                   # walls / windows of the original, recoloured
    if True:                                            # furniture: library icons in both modes
        for f in fixtures_in_order(scene.fixtures):
            if f.icon:
                for kind, pts, st in icon_lib.place(f.icon, f.cx, f.cy, f.w, f.d, f.rot, ppf, f.params):
                    fill, stroke, sw = icon_lib.STYLES[st]
                    q = [fr.p(*p) for p in pts]
                    width = max(1, int(round(sw * unit)))
                    if kind == "poly":
                        if fill:
                            d.polygon(q, fill=fill)
                        if stroke:
                            d.line(q + [q[0]], fill=stroke, width=width, joint="curve")
                    elif stroke:
                        d.line(q, fill=stroke, width=width, joint="curve")
            else:
                if len(f.outline) >= 3:
                    d.polygon([fr.p(*p) for p in f.outline], fill=STYLE["fixture_fill"])
                for det in f.details:
                    if len(det) >= 2:
                        pts = [fr.p(*p) for p in det]
                        d.line(pts + [pts[0]], fill=STYLE["fixture_line"], width=lw, joint="curve")
    # windows: wall band cleared, then a thin frame + two glass lines
    for w in scene.windows:
        x0, y0 = fr.p(w.x0, w.y0)
        x1, y1 = fr.p(w.x1, w.y1)
        d.rectangle([x0, y0, x1, y1], fill=STYLE["bg"])
        if w.orient == "h":
            for yy in (y0 + (y1 - y0) * 0.33, y0 + (y1 - y0) * 0.67):
                d.line([(x0, yy), (x1, yy)], fill=STYLE["window"], width=lw)
            d.line([(x0, y0), (x0, y1)], fill=STYLE["window"], width=lw)
            d.line([(x1, y0), (x1, y1)], fill=STYLE["window"], width=lw)
        else:
            for xx in (x0 + (x1 - x0) * 0.33, x0 + (x1 - x0) * 0.67):
                d.line([(xx, y0), (xx, y1)], fill=STYLE["window"], width=lw)
            d.line([(x0, y0), (x1, y0)], fill=STYLE["window"], width=lw)
            d.line([(x0, y1), (x1, y1)], fill=STYLE["window"], width=lw)
    if raster is None:
        for w in scene.walls:
            x0, y0 = fr.p(w.x0, w.y0)
            x1, y1 = fr.p(w.x1, w.y1)
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=STYLE["wall"])
    dw = max(1, int(round(2.2 * unit)))
    for door in scene.doors:
        g = _door_geometry(door)
        if not g:
            continue
        (hx, hy), r, a_closed, a_open, s, e = g
        HX, HY = fr.p(hx, hy)
        Rr = r * fr.R
        ox, oy = HX + Rr * math.cos(math.radians(a_open)), HY + Rr * math.sin(math.radians(a_open))
        d.line([(HX, HY), (ox, oy)], fill=STYLE["door"], width=dw)
        d.arc([HX - Rr, HY - Rr, HX + Rr, HY + Rr], s, e, fill=STYLE["door"], width=max(1, int(round(1.3 * unit))))
    for sym in scene.symbols:
        pts = [fr.p(*p) for p in sym.polygon]
        if sym.kind == "entrance":
            d.polygon(pts, fill=STYLE["entrance"])
        elif sym.kind == "shaft":
            _draw_shaft(d, pts, lw)
        elif sym.kind == "north":
            d.polygon(pts, fill=STYLE["wall"])
    halo = max(1, int(round(2.2 * unit)))
    for td in layout_text(scene, fr, fonts, scale=1.0):
        font = _font(fonts, False, td.size)
        colour = STYLE["label"] if td.bold else STYLE["dim"]
        if td.vertical:
            tw = int(_text_w(font, td.text) + td.size)
            th = int(td.size * 1.6)
            tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            ImageDraw.Draw(tile).text((tw / 2, th / 2), td.text, font=font, fill=colour + (255,), anchor="mm",
                                      stroke_width=halo, stroke_fill=STYLE["floor"] + (255,))
            tile = tile.rotate(-90 if td.rotation == "cw" else 90, expand=True)
            img.paste(tile, (int(td.x - tile.width / 2), int(td.y - tile.height / 2)), tile)
        else:
            # halo in the floor colour (a CAD "background mask"): legible over a chair or a table edge
            d.text((td.x, td.y), td.text, font=font, fill=colour, anchor="mm", stroke_width=halo,
                   stroke_fill=STYLE["floor"])
    if ss > 1:
        img = img.resize((fr0.W, fr0.H), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue(), fr0.W, fr0.H


def _draw_shaft(d, pts, lw):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    d.rectangle([x0, y0, x1, y1], fill=STYLE["shaft"], outline=STYLE["shaft_line"], width=lw)
    d.line([(x0, y0), (x1, y1)], fill=STYLE["shaft_line"], width=lw)
    d.line([(x1, y0), (x0, y1)], fill=STYLE["shaft_line"], width=lw)


def _paint_masks(img: Image.Image, fr: Frame, raster: dict):
    """Mode B: paint the original's layer masks in house colours (walls, fixtures, windows)."""
    import cv2

    k = raster["k"]
    canvas = np.asarray(img).copy()
    Hc, Wc = canvas.shape[:2]
    sx = k / fr.R
    M = np.array([[sx, 0, fr.ox * k], [0, sx, fr.oy * k]], np.float32)
    for key, colour in (("fixtures", STYLE["fixture_line"]), ("windows", STYLE["window"]), ("walls", STYLE["wall"])):
        m = raster.get(key)
        if m is None:
            continue
        a = cv2.warpAffine(m.astype(np.float32), M, (Wc, Hc), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderValue=0)
        a = np.clip(a, 0, 1)[..., None]
        canvas = (canvas * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)
    img.paste(Image.fromarray(canvas))


# ---------------------------------------------------------------------------------------------- SVG
def render_svg(scene: Scene, fonts: tuple[str, str], max_long_edge: int = 2048, textures: bool = True) -> str:
    fr = make_frame(scene, max_long_edge)
    unit = max_long_edge / 2048.0
    ppf = scene_ppf(scene)
    kinds = room_kinds(scene)
    rail_w = max(0.3 * inner_wall_px(scene) * fr.R, 2.2 * unit)
    o: list[str] = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{fr.W}" height="{fr.H}" '
                    f'viewBox="0 0 {fr.W} {fr.H}">',
                    f'<rect width="{fr.W}" height="{fr.H}" fill="{_hex(STYLE["bg"])}"/>']

    def pts(poly):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in (fr.p(*p) for p in poly))
    o.append('<g id="floors">')
    for r in scene.rooms:
        if r.kind != "drop" and len(r.polygon) >= 3 and kinds.get(r.id) not in ("balcony", "utility", "shaft"):
            o.append(f'<polygon points="{pts(r.polygon)}" fill="none" stroke="{_hex(STYLE["floor"])}" '
                     f'stroke-width="{1.6 * fr.R:.1f}" stroke-linejoin="round"/>')
    for r in scene.rooms:
        if r.kind == "drop" or len(r.polygon) < 3:
            continue
        kind = kinds.get(r.id)
        fill = STYLE["outdoor"] if kind == "balcony" else STYLE["service"] if kind == "utility" else \
            STYLE["shaft"] if kind == "shaft" else STYLE["floor"]
        o.append(f'<polygon id="{r.id}" class="{kind}" points="{pts(r.polygon)}" fill="{_hex(fill)}"/>')
        if textures and kind in TEXTURE_KINDS:
            col = STYLE["deck"] if kind == "balcony" else STYLE["texture"]
            segs = _texture_lines(kind, r.polygon, ppf)
            if segs:
                path = " ".join("M{:.1f},{:.1f} L{:.1f},{:.1f}".format(*fr.p(*a), *fr.p(*b)) for a, b in segs)
                o.append(f'<path d="{path}" stroke="{_hex(col)}" stroke-width="{0.9 * unit:.2f}" fill="none"/>')
    for r in scene.rooms:
        if kinds.get(r.id) in ("balcony", "utility") and len(r.polygon) >= 3:
            o.append(f'<polygon class="railing" points="{pts(r.polygon)}" fill="none" stroke="{_hex(STYLE["railing"])}" '
                     f'stroke-width="{rail_w:.1f}" stroke-linejoin="round"/>')
            o.append(f'<polygon points="{pts(r.polygon)}" fill="none" stroke="{_hex(STYLE["outdoor"])}" '
                     f'stroke-width="{rail_w / 3:.1f}" stroke-linejoin="round"/>')
    for r in scene.rooms:
        if kinds.get(r.id) == "shaft" and len(r.polygon) >= 3:
            o.append(_svg_shaft([fr.p(*p) for p in r.polygon], unit))
    o.append('</g><g id="fixtures" stroke-linejoin="round">')
    for f in fixtures_in_order(scene.fixtures):
        if f.icon:
            o.append(f'<g class="icon-{f.icon}">')
            for kind, pp, st in icon_lib.place(f.icon, f.cx, f.cy, f.w, f.d, f.rot, ppf, f.params):
                fill, stroke, sw = icon_lib.STYLES[st]
                q = " ".join(f"{x:.1f},{y:.1f}" for x, y in (fr.p(*p) for p in pp))
                fl = _hex(fill) if (kind == "poly" and fill) else "none"
                sk = f' stroke="{_hex(stroke)}" stroke-width="{sw * unit:.2f}"' if stroke else ""
                o.append(f'<{"polygon" if kind == "poly" else "polyline"} points="{q}" fill="{fl}"{sk}/>')
            o.append("</g>")
        else:
            if len(f.outline) >= 3:
                o.append(f'<polygon points="{pts(f.outline)}" fill="{_hex(STYLE["fixture_fill"])}"/>')
            for det in f.details:
                if len(det) >= 2:
                    o.append(f'<polygon points="{pts(det)}" fill="none" stroke="{_hex(STYLE["fixture_line"])}" '
                             f'stroke-width="1.1"/>')
    o.append('</g><g id="windows">')
    for w in scene.windows:
        x0, y0 = fr.p(w.x0, w.y0)
        x1, y1 = fr.p(w.x1, w.y1)
        o.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" fill="#FFFFFF" '
                 f'stroke="{_hex(STYLE["window"])}" stroke-width="{1.1 * unit:.2f}"/>')
        if w.orient == "h":
            for yy in (y0 + (y1 - y0) * 0.33, y0 + (y1 - y0) * 0.67):
                o.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="{_hex(STYLE["window"])}" '
                         f'stroke-width="{1.1 * unit:.2f}"/>')
        else:
            for xx in (x0 + (x1 - x0) * 0.33, x0 + (x1 - x0) * 0.67):
                o.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="{_hex(STYLE["window"])}" '
                         f'stroke-width="{1.1 * unit:.2f}"/>')
    o.append(f'</g><g id="walls" fill="{_hex(STYLE["wall"])}">')
    for w in scene.walls:
        x0, y0 = fr.p(w.x0, w.y0)
        x1, y1 = fr.p(w.x1, w.y1)
        o.append(f'<rect class="{w.kind}" x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}"/>')
    o.append(f'</g><g id="doors" fill="none" stroke="{_hex(STYLE["door"])}" stroke-width="{2.2 * unit:.2f}">')
    for door in scene.doors:
        g = _door_geometry(door)
        if not g:
            continue
        (hx, hy), r, a_closed, a_open, s, e = g
        HX, HY = fr.p(hx, hy)
        Rr = r * fr.R
        cx, cy = HX + Rr * math.cos(math.radians(a_closed)), HY + Rr * math.sin(math.radians(a_closed))
        ox, oy = HX + Rr * math.cos(math.radians(a_open)), HY + Rr * math.sin(math.radians(a_open))
        sweep = 1 if (a_open - a_closed) % 360 == 90 else 0
        o.append(f'<line x1="{HX:.1f}" y1="{HY:.1f}" x2="{ox:.1f}" y2="{oy:.1f}"/>')
        o.append(f'<path d="M{cx:.1f},{cy:.1f} A{Rr:.1f},{Rr:.1f} 0 0 {sweep} {ox:.1f},{oy:.1f}" '
                 f'stroke-width="{1.3 * unit:.2f}"/>')
    o.append('</g><g id="symbols">')
    for sym in scene.symbols:
        if sym.kind == "entrance":
            o.append(f'<polygon points="{pts(sym.polygon)}" fill="{_hex(STYLE["entrance"])}"/>')
        elif sym.kind == "shaft":
            o.append(_svg_shaft([fr.p(*q) for q in sym.polygon], unit))
        elif sym.kind == "north":
            o.append(f'<polygon points="{pts(sym.polygon)}" fill="{_hex(STYLE["wall"])}"/>')
    o.append(f'</g><g id="text" font-family="{FONT_STACK}" text-anchor="middle" dominant-baseline="central">')
    for td in layout_text(scene, fr, fonts):
        rot = ""
        if td.vertical:
            rot = f' transform="rotate({90 if td.rotation == "cw" else -90} {td.x:.1f} {td.y:.1f})"'
        colour = STYLE["label"] if td.bold else STYLE["dim"]
        o.append(f'<text x="{td.x:.1f}" y="{td.y:.1f}" font-size="{td.size:.1f}" fill="{_hex(colour)}" '
                 f'stroke="{_hex(STYLE["floor"])}" stroke-width="{2.2 * unit * 2:.1f}" paint-order="stroke"'
                 f' stroke-linejoin="round"{rot}>{escape(td.text)}</text>')
    o.append("</g></svg>")
    return "\n".join(o)


def _svg_shaft(p, unit) -> str:
    xs, ys = [q[0] for q in p], [q[1] for q in p]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    s = f'stroke="{_hex(STYLE["shaft_line"])}" stroke-width="{1.1 * unit:.2f}"'
    return (f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" fill="{_hex(STYLE["shaft"])}" {s}/>'
            f'<path d="M{x0:.1f},{y0:.1f} L{x1:.1f},{y1:.1f} M{x1:.1f},{y0:.1f} L{x0:.1f},{y1:.1f}" {s}/>')
