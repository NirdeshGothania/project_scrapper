"""
Scene -> DXF (AutoCAD R12 / AC1009 ASCII): the redraw as a CAD drawing.

Readable by every DXF consumer, including CADCraft (github.com/storytold/cadcraft), whose reader takes
AC1009 files and whose sample apartment uses the same AIA / NCS layer names:

  A-WALL       walls (SOLID fills)                 A-GLAZ   windows: both wall faces + the glass line
  A-DOOR       door leaves (LINE) and swings (ARC)  A-AREA   room boundaries (closed POLYLINE)
  A-ANNO       room names / dimensions (TEXT),      A-FURN   furniture blocks (INSERT)
               entrance marker                      P-FIXT   plumbing fixtures (WC, basin, sink ...)
  A-EQPM       equipment (hob, fridge)              L-PLNT   plants
  A-FLOR-PATT  floor finish hatch lines             A-FLOR-SHFT  shafts / ducts

Every furniture icon is a BLOCK (drawn from the same icon primitives as the PNG and SVG) placed with an
INSERT, so a CAD user can select, move or swap a bed as one object. Units are inches (1 ft = 12), y up.
"""

from __future__ import annotations

import math

from . import icons as icon_lib
from .render import room_kinds, scene_ppf
from .scene import Scene

LAYERS = [  # name, ACI colour
    ("0", 7), ("A-WALL", 7), ("A-GLAZ", 4), ("A-DOOR", 3), ("A-AREA", 9), ("A-ANNO", 2), ("A-FURN", 8),
    ("P-FIXT", 8), ("A-EQPM", 8), ("L-PLNT", 3), ("A-FLOR-PATT", 9), ("A-FLOR-SHFT", 8),
]


class _W:
    def __init__(self):
        self.out: list[str] = []

    def tag(self, code: int, value):
        if isinstance(value, float):
            value = f"{value:.4f}"
        self.out.append(f"{code}\n{value}")

    def text(self) -> str:
        return "\n".join(self.out) + "\n"


def _ascii(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")


def scene_to_dxf(scene: Scene, textures: bool = True) -> str:
    ppf = scene_ppf(scene)
    k = 12.0 / ppf                                    # px -> inches

    def P(x, y):
        return x * k, -y * k

    w = _W()
    # ---- header
    xs = [v for wl in scene.walls for v in (wl.x0, wl.x1)] or [0.0, scene.width]
    ys = [v for wl in scene.walls for v in (wl.y0, wl.y1)] or [0.0, scene.height]
    (ex0, ey1), (ex1, ey0) = P(min(xs), min(ys)), P(max(xs), max(ys))
    w.tag(0, "SECTION"); w.tag(2, "HEADER")
    w.tag(9, "$ACADVER"); w.tag(1, "AC1009")
    w.tag(9, "$INSBASE"); w.tag(10, 0.0); w.tag(20, 0.0); w.tag(30, 0.0)
    w.tag(9, "$EXTMIN"); w.tag(10, ex0); w.tag(20, ey0); w.tag(30, 0.0)
    w.tag(9, "$EXTMAX"); w.tag(10, ex1); w.tag(20, ey1); w.tag(30, 0.0)
    w.tag(9, "$LUNITS"); w.tag(70, 4)                 # architectural (feet-inches)
    w.tag(9, "$INSUNITS"); w.tag(70, 1)               # inches
    w.tag(0, "ENDSEC")
    # ---- tables
    w.tag(0, "SECTION"); w.tag(2, "TABLES")
    w.tag(0, "TABLE"); w.tag(2, "LTYPE"); w.tag(70, 1)
    w.tag(0, "LTYPE"); w.tag(2, "CONTINUOUS"); w.tag(70, 0); w.tag(3, "Solid line"); w.tag(72, 65)
    w.tag(73, 0); w.tag(40, 0.0)
    w.tag(0, "ENDTAB")
    w.tag(0, "TABLE"); w.tag(2, "LAYER"); w.tag(70, len(LAYERS))
    for name, col in LAYERS:
        w.tag(0, "LAYER"); w.tag(2, name); w.tag(70, 0); w.tag(62, col); w.tag(6, "CONTINUOUS")
    w.tag(0, "ENDTAB")
    w.tag(0, "ENDSEC")
    # ---- blocks: one per distinct furniture item (icon, size, seats)
    blocks: dict[tuple, str] = {}
    for f in scene.fixtures:
        if not f.icon:
            continue
        wi, di = round(f.w * k), round(f.d * k)
        key = (f.icon, wi, di, int((f.params or {}).get("seats", 0)))
        if key not in blocks:
            blocks[key] = f"HM-{f.icon.upper().replace('_', '-')}-{wi}X{di}" + (f"-S{key[3]}" if key[3] else "")
    w.tag(0, "SECTION"); w.tag(2, "BLOCKS")
    for (icon, wi, di, seats), name in blocks.items():
        w.tag(0, "BLOCK"); w.tag(8, "0"); w.tag(2, name); w.tag(70, 0)
        w.tag(10, 0.0); w.tag(20, 0.0); w.tag(30, 0.0); w.tag(3, name)
        params = {"seats": seats} if seats else None
        wf, df = wi / 12.0, di / 12.0
        for kind, pts, _st in icon_lib.shapes(icon, wf, df, params):
            # icon frame (feet, y down from the back) -> block frame (inches, centred, back at +y)
            q = [((x - wf / 2) * 12.0, (df / 2 - y) * 12.0) for x, y in pts]
            _polyline(w, "0", q, closed=(kind == "poly"))
        w.tag(0, "ENDBLK"); w.tag(8, "0")
    w.tag(0, "ENDSEC")
    # ---- entities
    w.tag(0, "SECTION"); w.tag(2, "ENTITIES")
    kinds = room_kinds(scene)
    for r in scene.rooms:
        if len(r.polygon) >= 3 and r.kind != "drop":
            _polyline(w, "A-AREA", [P(*p) for p in r.polygon], closed=True)
            if textures:
                from .hatch import floor_pattern_for
                from .render import _texture_lines
                if floor_pattern_for(kinds.get(r.id, "")):
                    for a, b in _texture_lines(kinds.get(r.id, ""), r.polygon, ppf):
                        _line(w, "A-FLOR-PATT", P(*a), P(*b))
            if kinds.get(r.id) == "shaft":
                xs_, ys_ = [p[0] for p in r.polygon], [p[1] for p in r.polygon]
                _line(w, "A-FLOR-SHFT", P(min(xs_), min(ys_)), P(max(xs_), max(ys_)))
                _line(w, "A-FLOR-SHFT", P(max(xs_), min(ys_)), P(min(xs_), max(ys_)))
    for wl in scene.walls:
        a, b, c, d = P(wl.x0, wl.y0), P(wl.x1, wl.y0), P(wl.x0, wl.y1), P(wl.x1, wl.y1)
        w.tag(0, "SOLID"); w.tag(8, "A-WALL")
        for i, (x, y) in enumerate((a, b, c, d)):      # SOLID corner order 1-2-3-4 draws 1-2-4-3
            w.tag(10 + i, x); w.tag(20 + i, y); w.tag(30 + i, 0.0)
    for win in scene.windows:
        if win.orient == "h":
            for y in (win.y0, (win.y0 + win.y1) / 2, win.y1):
                _line(w, "A-GLAZ", P(win.x0, y), P(win.x1, y))
        else:
            for x in (win.x0, (win.x0 + win.x1) / 2, win.x1):
                _line(w, "A-GLAZ", P(x, win.y0), P(x, win.y1))
    from .render import _door_geometry
    for door in scene.doors:
        g = _door_geometry(door)
        if not g:
            continue
        (hx, hy), r, a_closed, a_open, s, e = g
        H = P(hx, hy)
        R = r * k
        _line(w, "A-DOOR", H, (H[0] + R * math.cos(math.radians(-a_open)), H[1] + R * math.sin(math.radians(-a_open))))
        # image angles run clockwise (y down); CAD arcs run counter-clockwise (y up): negate and swap
        w.tag(0, "ARC"); w.tag(8, "A-DOOR"); w.tag(10, H[0]); w.tag(20, H[1]); w.tag(30, 0.0); w.tag(40, R)
        w.tag(50, (-e) % 360); w.tag(51, (-s) % 360)
    for f in scene.fixtures:
        if not f.icon:
            continue
        wi, di = round(f.w * k), round(f.d * k)
        name = blocks[(f.icon, wi, di, int((f.params or {}).get("seats", 0)))]
        layer = icon_lib.META.get(f.icon, {}).get("layer", "A-FURN")
        x, y = P(f.cx, f.cy)
        # rot (image, clockwise, 0 = back to the top) -> CAD rotation (counter-clockwise, back to +y)
        rot = {0: 0.0, 90: 270.0, 180: 180.0, 270: 90.0}.get(f.rot, 0.0)
        w.tag(0, "INSERT"); w.tag(8, layer); w.tag(2, name); w.tag(10, x); w.tag(20, y); w.tag(30, 0.0)
        w.tag(41, 1.0); w.tag(42, 1.0); w.tag(43, 1.0); w.tag(50, rot)
    for t in scene.texts:
        for s_, box in ((t.label, t.label_box), (t.dim, t.dim_box)):
            if not s_ or not box:
                continue
            cx, cy = P((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            h = max(3.0, (box[3] - box[1] if not t.vertical else box[2] - box[0]) * k * 0.8)
            w.tag(0, "TEXT"); w.tag(8, "A-ANNO"); w.tag(10, cx); w.tag(20, cy); w.tag(30, 0.0); w.tag(40, h)
            w.tag(1, _ascii(s_.upper()))
            if t.vertical:
                w.tag(50, 270.0 if getattr(t, "rotation", "ccw") == "cw" else 90.0)
            w.tag(72, 1); w.tag(11, cx); w.tag(21, cy); w.tag(31, 0.0); w.tag(73, 2)
    for sym in scene.symbols:
        if sym.kind == "entrance" and len(sym.polygon) >= 3:
            p = [P(*q) for q in sym.polygon[:3]]
            w.tag(0, "SOLID"); w.tag(8, "A-ANNO")
            for i, (x, y) in enumerate((p[0], p[1], p[2], p[2])):
                w.tag(10 + i, x); w.tag(20 + i, y); w.tag(30 + i, 0.0)
    w.tag(0, "ENDSEC")
    w.tag(0, "EOF")
    return w.text()


def _line(w: _W, layer: str, a, b):
    w.tag(0, "LINE"); w.tag(8, layer)
    w.tag(10, a[0]); w.tag(20, a[1]); w.tag(30, 0.0)
    w.tag(11, b[0]); w.tag(21, b[1]); w.tag(31, 0.0)


def _polyline(w: _W, layer: str, pts, closed: bool):
    if len(pts) < 2:
        return
    w.tag(0, "POLYLINE"); w.tag(8, layer); w.tag(66, 1); w.tag(10, 0.0); w.tag(20, 0.0); w.tag(30, 0.0)
    w.tag(70, 1 if closed else 0)
    for x, y in pts:
        w.tag(0, "VERTEX"); w.tag(8, layer); w.tag(10, x); w.tag(20, y); w.tag(30, 0.0)
    w.tag(0, "SEQEND"); w.tag(8, layer)


def read_dxf_summary(text: str) -> dict:
    """Minimal DXF reader for tests and checks: sections, entity counts per (type, layer), blocks,
    block references - enough to prove the file is well formed and complete."""
    lines = text.splitlines()
    if len(lines) % 2:
        raise ValueError("odd number of lines: not a tag stream")
    pairs = [(int(lines[i].strip()), lines[i + 1].strip()) for i in range(0, len(lines), 2)]
    sections, counts, blocks, inserts, layers = [], {}, set(), [], set()
    section = None
    i = 0
    while i < len(pairs):
        c, v = pairs[i]
        if c == 0 and v == "SECTION":
            section = pairs[i + 1][1]
            sections.append(section)
        elif c == 0 and v == "ENDSEC":
            section = None
        elif c == 0 and section == "TABLES" and v == "LAYER" and pairs[i + 1][0] == 2:
            layers.add(pairs[i + 1][1])
        elif c == 0 and section == "BLOCKS" and v == "BLOCK":
            j = i + 1
            while pairs[j][0] != 2:
                j += 1
            blocks.add(pairs[j][1])
        elif c == 0 and section == "ENTITIES" and v not in ("VERTEX", "SEQEND", "ENDSEC"):
            layer, name = None, None
            j = i + 1
            while j < len(pairs) and pairs[j][0] != 0:
                if pairs[j][0] == 8:
                    layer = pairs[j][1]
                if pairs[j][0] == 2:
                    name = pairs[j][1]
                j += 1
            counts[(v, layer)] = counts.get((v, layer), 0) + 1
            if v == "INSERT":
                inserts.append(name)
        i += 1
    if pairs[-1] != (0, "EOF"):
        raise ValueError("no EOF")
    return {"sections": sections, "counts": counts, "blocks": blocks, "inserts": inserts, "layers": layers}
