"""
scene.json (the 2D redraw's vector model) -> 3D model.

Nothing is detected again: the 3D model is a deterministic extrusion of what the 2D engine measured.

  walls       every wall rectangle extruded to the wall height (charcoal cap, like the 2D plan's walls);
              "thin" walls that face a balcony or the outside are glass railings, others thin partitions
  doors       wall gaps: a lintel from the door head to the ceiling between the two jambs; a leaf, open
              90 degrees on its hinge, where the 2D engine found (or inferred) the swing
  windows     wall gaps classified by what lies on each side (probed in the room polygons):
                balcony | outside      -> glass railing
                balcony | room         -> full-height sliding door
                toilet  | anything     -> ventilator (high sill)
                kitchen / utility      -> 3'6" sill, else 2'6"; each with frame, glass, sill and lintel
  floors      every room polygon, finish by room type (oak planks, 600 / 300 mm tiles, deck)
  slab        the unit's footprint under everything (shows at door thresholds) + its edge
  furniture   every fixture icon as a 3D model (furniture.py), same centre / size / rotation as in 2D

Units: plan pixels -> metres with S = 0.3048 / px_per_ft. World = glTF frame (mesh.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..cv.scene import Door, Scene, Wall, Window
from .furniture import MODELS, build_icon, place_matrix
from .materials import FLOOR_BY_KIND
from .mesh import FT, MeshBuilder, Node


@dataclass
class Options:
    wall_height_ft: float = 10.0
    door_head_ft: float = 7.0
    window_head_ft: float = 7.0
    sill_ft: float = 2.5
    kitchen_sill_ft: float = 3.5
    wet_sill_ft: float = 4.5
    railing_ft: float = 3.5
    slab_ft: float = 0.5
    furniture: bool = True
    door_leaves: bool = True

    @classmethod
    def from_cfg(cls, c: dict | None, **over) -> "Options":
        c = dict(c or {})
        c.update(over)
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: c[k] for k in names if k in c})


@dataclass
class Label:
    lines: list[str]
    anchor: tuple[float, float, float]           # world point on the floor
    room_id: str | None = None
    kind: str = "other"                          # room type of this label (bedroom, toilet, ...)
    name: str = ""                               # label text as read from the plan ("MASTER BED RM.")
    dim: str = ""                                # its dimension text ('12\'0"X14\'0"')
    generic: bool = False                        # name made up from the room type (no label read)


GENERIC_NAMES = {"bedroom": "Bedroom", "toilet": "Toilet", "kitchen": "Kitchen", "living": "Living",
                 "dining": "Dining", "balcony": "Balcony", "utility": "Utility", "study": "Study",
                 "foyer": "Foyer", "servant": "Servant Room"}


@dataclass
class Model:
    nodes: list[Node]
    labels: list[Label] = field(default_factory=list)
    rooms: list[dict] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def triangles(self) -> int:
        return sum(n.triangles for n in self.nodes)

    def bounds(self, exclude=("ground",)):
        bb = [n.bounds() for n in self.nodes if n.group not in exclude]
        bb = [b for b in bb if b is not None]
        if not bb:
            return np.zeros(3), np.ones(3)
        return np.min([b[0] for b in bb], 0), np.max([b[1] for b in bb], 0)


# ---------------------------------------------------------------------------------------------- helpers
def _ppf(scene: Scene) -> float:
    from ..cv.render import scene_ppf
    return scene_ppf(scene)


def _inner_t(scene: Scene) -> float:
    from ..cv.render import inner_wall_px
    return inner_wall_px(scene)


class _Rooms:
    """Which room (and room type) holds a plan point."""

    def __init__(self, scene: Scene):
        from shapely.geometry import Point, Polygon
        from shapely.prepared import prep

        from ..cv.furnish import room_type
        from ..cv.render import room_kinds
        self._Point = Point
        self.kinds = room_kinds(scene)
        # a region the 2D engine marked outdoor because a balcony merged into it (LIVING + DINING + BAL. in
        # one region, or a living room with no balcony label at all) is mostly that room: it gets the room's
        # floor and windows, not a deck
        for r in scene.rooms:
            if self.kinds.get(r.id) != "balcony":
                continue
            types = [room_type(scene.text(t).label) for t in r.text_ids if scene.text(t) and scene.text(t).label]
            indoor = [t for t in types if t not in ("balcony", "other")]
            if indoor and len(indoor) >= types.count("balcony"):
                self.kinds[r.id] = "living" if len(set(indoor)) > 1 else indoor[0]
        self.polys = []
        for r in scene.rooms:
            if r.kind == "drop" or len(r.polygon) < 3:
                continue
            try:
                p = Polygon(r.polygon).buffer(0)
            except Exception:                                  # noqa: BLE001 - a broken polygon is skipped
                continue
            if not p.is_empty:
                self.polys.append((r.id, prep(p), p))

    def at(self, x: float, y: float) -> str | None:
        pt = self._Point(x, y)
        for rid, pp, _ in self.polys:
            if pp.contains(pt):
                return rid
        return None

    def kind_at(self, x: float, y: float) -> str:
        rid = self.at(x, y)
        return self.kinds.get(rid, "other") if rid else "outside"

    def sides(self, rect, orient: str, reach: float) -> tuple[str, str]:
        """Room types on the two sides of an opening (h: above / below, v: left / right), by majority over
        three probes along it."""
        x0, y0, x1, y1 = rect
        out = []
        for sgn in (-1, 1):
            votes: dict[str, int] = {}
            for f in (0.25, 0.5, 0.75):
                if orient == "h":
                    x, y = x0 + f * (x1 - x0), (y0 if sgn < 0 else y1) + sgn * reach
                else:
                    x, y = (x0 if sgn < 0 else x1) + sgn * reach, y0 + f * (y1 - y0)
                k = self.kind_at(x, y)
                votes[k] = votes.get(k, 0) + 1
            inside = {k: v for k, v in votes.items() if k != "outside"}
            out.append(max(inside, key=inside.get) if inside and sum(inside.values()) >= 2 else
                       max(votes, key=votes.get))
        return out[0], out[1]


def merge_openings(items: list, tol: float) -> list:
    """Stacked slices of one opening (the run-length cover splits a slanted gap into strips) -> one rect.
    Swing information of any slice is kept."""
    out: list = []
    for o in sorted(items, key=lambda o: (o.orient, o.y0 if o.orient == "h" else o.x0)):
        merged = False
        for m in out:
            if m.orient != o.orient:
                continue
            if o.orient == "h":
                a0, a1, b0, b1 = m.x0, m.x1, o.x0, o.x1
                touch = o.y0 <= m.y1 + tol and m.y0 <= o.y1 + tol
            else:
                a0, a1, b0, b1 = m.y0, m.y1, o.y0, o.y1
                touch = o.x0 <= m.x1 + tol and m.x0 <= o.x1 + tol
            ov = min(a1, b1) - max(a0, b0)
            if touch and ov >= 0.7 * min(a1 - a0, b1 - b0):
                m.x0, m.y0, m.x1, m.y1 = min(m.x0, o.x0), min(m.y0, o.y0), max(m.x1, o.x1), max(m.y1, o.y1)
                if isinstance(m, Door) and isinstance(o, Door):
                    if not m.hinge and o.hinge:
                        m.hinge, m.swing, m.detected, m.inferred = o.hinge, o.swing, o.detected, o.inferred
                    m.entrance = m.entrance or o.entrance
                merged = True
                break
        if not merged:
            out.append(type(o)(**{k: (list(v) if isinstance(v, list) else v) for k, v in o.__dict__.items()}))
    return out


def opening_band(o, walls: list[Wall], tol: float, t_default: float):
    """The wall band an opening sits in: (cross0, cross1, jambs) where jambs = number of opening ends that
    meet a wall. A gap traced thinner than its walls is widened to them."""
    if o.orient == "h":
        a0, a1, c0, c1 = o.x0, o.x1, o.y0, o.y1
    else:
        a0, a1, c0, c1 = o.y0, o.y1, o.x0, o.x1
    bands, ends = [], set()
    for w in walls:
        if o.orient == "h":
            wa0, wa1, wc0, wc1 = w.x0, w.x1, w.y0, w.y1
        else:
            wa0, wa1, wc0, wc1 = w.y0, w.y1, w.x0, w.x1
        if wc1 < c0 - tol or wc0 > c1 + tol:                  # not level with the opening
            continue
        for end, pos in ((0, a0), (1, a1)):
            if wa0 - tol <= pos <= wa1 + tol:
                ends.add(end)
                if w.orient == o.orient:                       # a collinear wall: its band is the opening's
                    bands.append((wc0, wc1))
    if bands:
        lo = float(np.median([b[0] for b in bands]))
        hi = float(np.median([b[1] for b in bands]))
        if hi - lo < 1e-6:
            lo, hi = c0, c1
    else:
        mid = (c0 + c1) / 2
        t = max(c1 - c0, t_default)
        lo, hi = mid - t / 2, mid + t / 2
    return lo, hi, len(ends)


# ---------------------------------------------------------------------------------------------- builder
def build_model(scene: Scene, opts: Options | None = None, wall_height_ft: float | None = None) -> Model:
    o = opts or Options()
    H_ft = wall_height_ft if wall_height_ft is not None else o.wall_height_ft
    ppf = _ppf(scene)
    S = FT / ppf                                                     # metres per plan pixel
    H = H_ft * FT
    t_in = _inner_t(scene)
    tol = max(2.0, 0.6 * t_in)
    rooms = _Rooms(scene)
    reach = t_in * 0.5 + 0.75 * ppf
    nodes: list[Node] = []
    stats: dict[str, Any] = {"px_per_ft": round(ppf, 3), "wall_height_ft": H_ft}

    def X(v):
        return v * S

    # ------------------------------------------------------------------ walls
    wb = MeshBuilder()
    railings = MeshBuilder()
    n_rail = 0
    for w in scene.walls:
        if w.kind == "thin":
            a, b = rooms.sides((w.x0, w.y0, w.x1, w.y1), w.orient, reach)
            if "balcony" in (a, b) or "outside" in (a, b):
                _railing(railings, w, S, o.railing_ft * FT)
                n_rail += 1
                continue
        wb.box(X(w.x0), X(w.x1), -0.01, H, X(w.y0), X(w.y1), "wall", top="wall_cap")
    stats["walls"] = len(scene.walls)

    # ------------------------------------------------------------------ doors
    ob = MeshBuilder()
    leaves = MeshBuilder()
    doors = merge_openings(scene.doors, tol=1.5)
    n_lintel = n_leaf = 0
    door_head = min(o.door_head_ft * FT, H)
    for d in doors:
        lo, hi, jambs = opening_band(d, scene.walls, tol, t_in)
        if jambs < 2:                                               # an open side of a room, not a door
            continue
        x0, x1, y0, y1 = _rect(d, lo, hi)
        if H > door_head + 1e-3:
            ob.box(X(x0), X(x1), door_head, H, X(y0), X(y1), "wall", top="wall_cap")
            n_lintel += 1
        if o.door_leaves and d.hinge and d.swing:
            _door_leaf(leaves, d, S, door_head, (hi - lo))
            n_leaf += 1
    stats.update(doors=len(doors), lintels=n_lintel, door_leaves=n_leaf)

    # ------------------------------------------------------------------ windows
    glass = MeshBuilder()
    wins = merge_openings(scene.windows, tol=1.5)
    kinds_count: dict[str, int] = {}
    for wn in wins:
        lo, hi, _ = opening_band(wn, scene.walls, tol, t_in)
        x0, x1, y0, y1 = _rect(wn, lo, hi)
        a, b = rooms.sides((wn.x0, wn.y0, wn.x1, wn.y1), wn.orient, reach)
        kind = _window_kind(a, b)
        kinds_count[kind] = kinds_count.get(kind, 0) + 1
        if kind == "railing":
            _railing(railings, Wall(x0, y0, x1, y1, "thin"), S, o.railing_ft * FT)
            continue
        sill = {"sliding": 0.0, "ventilator": o.wet_sill_ft, "kitchen": o.kitchen_sill_ft}.get(kind, o.sill_ft) * FT
        head = min((o.door_head_ft if kind == "sliding" else o.window_head_ft) * FT, H)
        _window(ob, glass, x0, x1, y0, y1, wn.orient, S, sill, head, H)
    stats["windows"] = kinds_count

    # ------------------------------------------------------------------ floors + slab
    floor_nodes, room_meta = _floors(scene, rooms, S, ppf)
    slab = _slab(scene, S, t_in, o.slab_ft * FT)

    # ------------------------------------------------------------------ furniture
    furn: list[Node] = []
    if o.furniture:
        furn = _furniture(scene, S, ppf, rooms)
    stats["furniture"] = len(furn)

    if not wb.empty:
        nodes.append(wb.node("walls", "walls"))
    if not ob.empty:
        nodes.append(ob.node("lintels_sills", "openings"))
    if not glass.empty:
        nodes.append(glass.node("windows", "openings"))
    if not railings.empty:
        nodes.append(railings.node("railings", "openings"))
    if not leaves.empty:
        nodes.append(leaves.node("doors", "openings"))
    nodes += floor_nodes
    if slab is not None:
        nodes.append(slab)
    nodes += furn

    labels = []
    from ..cv.furnish import room_type
    named = set()
    for t in scene.texts:
        if not (t.label or t.dim):
            continue
        b = t.label_box or t.box()
        if not b:
            continue
        lines = [s for s in ((t.label or "").upper(), (t.dim or "").upper()) if s]
        kind = room_type(t.label) if t.label else rooms.kinds.get(t.room_id, "other")
        if kind == "other" and t.room_id:
            kind = rooms.kinds.get(t.room_id, "other")
        labels.append(Label(lines, (X((b[0] + b[2]) / 2), 0.02, X((b[1] + b[3]) / 2)), t.room_id, kind,
                            name=t.label or "", dim=t.dim or ""))
        if t.label and t.room_id:
            named.add(t.room_id)
    # a room the 2D engine typed but whose name was not read still gets a (generic) name
    for rid, _, poly in rooms.polys:
        kind = rooms.kinds.get(rid, "other")
        if rid in named or kind not in GENERIC_NAMES or poly.area < 20 * ppf * ppf:
            continue
        p = poly.representative_point() if not poly.contains(poly.centroid) else poly.centroid
        labels.append(Label([GENERIC_NAMES[kind].upper()], (X(p.x), 0.02, X(p.y)), rid, kind,
                            name=GENERIC_NAMES[kind], generic=True))
    stats["railings"] = n_rail + kinds_count.get("railing", 0)
    model = Model(nodes, labels, room_meta, stats)
    model.stats["triangles"] = model.triangles
    return model


def _rect(o, lo, hi):
    if o.orient == "h":
        return o.x0, o.x1, lo, hi
    return lo, hi, o.y0, o.y1


def _window_kind(a: str, b: str) -> str:
    s = {a, b}
    if "balcony" in s:
        other = (s - {"balcony"}) or {"balcony"}
        if other <= {"outside", "balcony"}:
            return "railing"
        return "sliding"
    if "toilet" in s:
        return "ventilator"
    if s & {"kitchen", "utility"}:
        return "kitchen"
    return "window"


def _railing(b: MeshBuilder, w: Wall, S: float, h: float):
    """Glass balustrade with a steel top rail, centred in the (thin) wall band."""
    x0, x1, y0, y1 = w.x0 * S, w.x1 * S, w.y0 * S, w.y1 * S
    if (x1 - x0) >= (y1 - y0):
        zc = (y0 + y1) / 2
        b.box(x0, x1, 0.08, h - 0.06, zc - 0.012, zc + 0.012, "glass")
        b.box(x0, x1, h - 0.06, h, zc - 0.03, zc + 0.03, "rail")
        for x in (x0, x1 - 0.04):
            b.box(x, x + 0.04, 0, h - 0.06, zc - 0.025, zc + 0.025, "rail")
    else:
        xc = (x0 + x1) / 2
        b.box(xc - 0.012, xc + 0.012, 0.08, h - 0.06, y0, y1, "glass")
        b.box(xc - 0.03, xc + 0.03, h - 0.06, h, y0, y1, "rail")
        for z in (y0, y1 - 0.04):
            b.box(xc - 0.025, xc + 0.025, 0, h - 0.06, z, z + 0.04, "rail")


def _window(ob: MeshBuilder, glass: MeshBuilder, x0, x1, y0, y1, orient, S, sill, head, H):
    """Sill wall + stone sill board, lintel, aluminium frame and glass in the middle of the band."""
    X0, X1, Z0, Z1 = x0 * S, x1 * S, y0 * S, y1 * S
    if sill > 0.01:
        ob.box(X0, X1, -0.01, sill, Z0, Z1, "wall", top="sill")
    if H > head + 1e-3:
        ob.box(X0, X1, head, H, Z0, Z1, "wall", top="wall_cap")
    fw, ft = 0.05, 0.06                                              # frame width / depth (m)
    if orient == "h":
        zc = (Z0 + Z1) / 2
        L = X1 - X0
        glass.box(X0 + fw, X1 - fw, sill + fw, head - fw, zc - 0.006, zc + 0.006, "glass")
        for xa in [X0, X1 - fw] + ([X0 + L / 2 - fw / 2] if L > 1.2 else []):
            glass.box(xa, xa + fw, sill, head, zc - ft / 2, zc + ft / 2, "frame")
        glass.box(X0, X1, sill, sill + fw, zc - ft / 2, zc + ft / 2, "frame")
        glass.box(X0, X1, head - fw, head, zc - ft / 2, zc + ft / 2, "frame")
    else:
        xc = (X0 + X1) / 2
        L = Z1 - Z0
        glass.box(xc - 0.006, xc + 0.006, sill + fw, head - fw, Z0 + fw, Z1 - fw, "glass")
        for za in [Z0, Z1 - fw] + ([Z0 + L / 2 - fw / 2] if L > 1.2 else []):
            glass.box(xc - ft / 2, xc + ft / 2, sill, head, za, za + fw, "frame")
        glass.box(xc - ft / 2, xc + ft / 2, sill, sill + fw, Z0, Z1, "frame")
        glass.box(xc - ft / 2, xc + ft / 2, head - fw, head, Z0, Z1, "frame")


def _door_leaf(b: MeshBuilder, d: Door, S: float, head: float, band_px: float):
    """The leaf standing open 90 degrees on its hinge, into the room it swings into (as drawn in 2D)."""
    from ..cv.render import _door_geometry
    g = _door_geometry(d)
    if not g:
        return
    (hx, hy), radius, _, a_open, _, _ = g
    ang = math.radians(a_open)
    ux, uy = math.cos(ang), math.sin(ang)                           # image frame (y down) = world (X, Z)
    L = max(0.4, radius * S - 0.02)
    t = 0.04
    p0 = (hx * S, hy * S)
    px, pz = -uy, ux                                               # across the leaf
    poly = [(p0[0] + px * t / 2, p0[1] + pz * t / 2), (p0[0] + px * t / 2 + ux * L, p0[1] + pz * t / 2 + uy * L),
            (p0[0] - px * t / 2 + ux * L, p0[1] - pz * t / 2 + uy * L), (p0[0] - px * t / 2, p0[1] - pz * t / 2)]
    b.prism(poly, 0.01, head - 0.02, "door_entrance" if d.entrance else "door")
    # handle on the free edge
    hxh, hzh = p0[0] + ux * (L - 0.08), p0[1] + uy * (L - 0.08)
    b.box(hxh - 0.02, hxh + 0.02, 0.98, 1.08, hzh - 0.02, hzh + 0.02, "steel")


def _simplify(poly, tol):
    from shapely.geometry import Polygon
    try:
        p = Polygon(poly).buffer(0)
        if p.is_empty:
            return []
        p = p.simplify(tol, preserve_topology=True)
        geoms = getattr(p, "geoms", [p])
        return [list(g.exterior.coords)[:-1] for g in geoms if g.area > 0]
    except Exception:                                                # noqa: BLE001
        return []


def _floors(scene: Scene, rooms: _Rooms, S: float, ppf: float) -> tuple[list[Node], list[dict]]:
    nodes, meta = [], []
    for r in scene.rooms:
        if r.kind == "drop" or len(r.polygon) < 3:
            continue
        kind = rooms.kinds.get(r.id, "other")
        mat = FLOOR_BY_KIND.get(kind, "floor_tile")
        polys = _simplify(r.polygon, 0.6)
        if not polys:
            continue
        b = MeshBuilder()
        for p in polys:
            b.prism([(x * S, y * S) for x, y in p], -0.03, 0.0, mat)
        xs = [x for p in polys for x, _ in p]
        ys = [y for p in polys for _, y in p]
        wide = (max(xs) - min(xs)) >= (max(ys) - min(ys))
        angle = 0 if (mat == "floor_wood") == wide else 90            # planks along, deck across the long side
        pattern = {"kind": None, "angle": angle, "origin": [min(xs) * S, min(ys) * S]}
        from .materials import material
        pattern["kind"] = material(mat).pattern
        labels = [scene.text(t).label for t in r.text_ids if scene.text(t) and scene.text(t).label]
        dims = [scene.text(t).dim for t in r.text_ids if scene.text(t) and scene.text(t).dim]
        area_m2 = sum(abs(_area(p)) for p in polys) * S * S
        info = {"room_id": r.id, "type": kind, "labels": labels, "dimensions": dims,
                "area_sqft": round(area_m2 / (FT * FT), 1)}
        nodes.append(b.node(f"floor_{r.id}", "floors", extras=info, pattern=pattern if pattern["kind"] else None))
        meta.append(info)
    return nodes, meta


def _area(p):
    x = np.array([q[0] for q in p])
    y = np.array([q[1] for q in p])
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _slab(scene: Scene, S: float, t_in: float, thickness: float) -> Node | None:
    """The unit's footprint: rooms (grown into their walls) + walls + openings."""
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    parts = []
    for r in scene.rooms:
        if r.kind != "drop" and len(r.polygon) >= 3:
            try:
                parts.append(Polygon(r.polygon).buffer(t_in * 0.75, join_style=2))
            except Exception:                                        # noqa: BLE001
                pass
    for o in [*scene.walls, *scene.doors, *scene.windows]:
        if o.x1 > o.x0 and o.y1 > o.y0:
            parts.append(box(o.x0, o.y0, o.x1, o.y1))
    if not parts:
        return None
    u = unary_union(parts).buffer(1.0, join_style=2).buffer(-1.0, join_style=2).simplify(0.8)
    b = MeshBuilder()
    for g in getattr(u, "geoms", [u]):
        if g.area <= 0:
            continue
        b.prism([(x * S, y * S) for x, y in list(g.exterior.coords)[:-1]], -thickness, -0.01, "slab_side",
                top="slab_top")
    return None if b.empty else b.node("slab", "slab")


def _furniture(scene: Scene, S: float, ppf: float, rooms: _Rooms) -> list[Node]:
    from ..cv.render import fixtures_in_order
    out = []
    for i, f in enumerate(fixtures_in_order(scene.fixtures)):
        b = MeshBuilder()
        if f.icon and f.icon in MODELS and f.w > 0 and f.d > 0:
            w_ft, d_ft = f.w / ppf, f.d / ppf
            with b.frame(place_matrix(f.cx * S, f.cy * S, 0.0, w_ft, d_ft, f.rot)):
                build_icon(b, f.icon, w_ft, d_ft, f.params)
            name = f"{f.icon}_{i + 1}"
        elif len(f.outline) >= 3:                                     # traced silhouette: a 2 ft block
            for p in _simplify(f.outline, 0.5):
                b.prism([(x * S, y * S) for x, y in p], 0.0, 2.0 * FT, "fixture")
            name = f"fixture_{i + 1}"
        else:
            continue
        if not b.empty:
            out.append(b.node(name, "furniture", extras={"icon": f.icon, "room_id": f.room_id,
                                                         "size_ft": [round(f.w / ppf, 2), round(f.d / ppf, 2)]}))
    return out
