"""
S8b Placement solver for furniture icons: the CAD idea of object snaps, applied to the redraw.

Detection says roughly where an item is and which wall it backs onto; this makes it sit right:

1. wall snap   - the item's back edge is moved onto the facing edge of its room (a wall or a partition
                 line), with a small per-item gap (a bed, counter or wardrobe stands flush, a sofa a
                 little off the wall);
2. constraints - the item must lie inside its room, keep clear of door swings and of the walking zone
                 in front of every opening, and not collide with items already placed (sinks and hobs
                 sit ON counters, side tables beside a sofa set - those pairs may overlap);
3. search      - the smallest shift along the wall that satisfies 2 is taken (0, +-1", +-2" ... up to
                 3 ft); items that can't be placed sensibly (mostly outside their room) are dropped;
4. groups      - side tables move with their bed;
5. alignment   - beds, dining sets, sofa sets and TV units centre on their wall segment when they
                 are already close to it; positions are rounded to whole inches.

Large items are placed first, so a side table yields to the bed and not the other way round.
"""

from __future__ import annotations

import math

from shapely.geometry import Polygon, box as sbox

from .scene import Door, Fixture, Room, Wall

SIDE_OF_ROT = {0: "top", 90: "right", 180: "bottom", 270: "left"}

# gap between the item's back and the wall, in feet
WALL_GAP = {"bed": 0.05, "wardrobe": 0.0, "counter": 0.0, "sink": 0.0, "hob": 0.0, "wc": 0.0, "basin": 0.0,
            "shower": 0.0, "tv_unit": 0.05, "sofa": 0.2, "sofa_set": 0.15, "armchair": 0.3, "side_table": 0.05,
            "washing_machine": 0.05, "desk": 0.0, "fridge": 0.05, "bathtub": 0.0, "dressing_table": 0.0,
            "shoe_rack": 0.0, "vanity": 0.0}
FLOATING = {"dining_set", "coffee_table", "rug", "chair", "plant", "plant_tall", "round_dining"}
CENTRE_ON_WALL = {"bed", "dining_set", "sofa_set", "tv_unit", "round_dining"}
STACKS = {frozenset(p) for p in (("counter", "sink"), ("counter", "hob"), ("side_table", "sofa_set"),
                                 ("rug", "sofa_set"), ("rug", "coffee_table"), ("rug", "dining_set"),
                                 ("counter", "fridge"), ("vanity", "basin"))}
# clear floor kept in front of an item (feet) once it is placed - NKBA-style planning clearances:
# 21 in in front of a WC / basin (code minimum), a 2 ft walkway at a bed's foot and for wardrobe doors,
# a 3 ft work aisle in front of a kitchen counter
CLEARANCE = {"wc": 1.75, "basin": 1.75, "vanity": 1.75, "shower": 1.5, "bathtub": 1.5, "bed": 2.0,
             "wardrobe": 2.0, "counter": 3.0, "washing_machine": 1.75, "fridge": 2.5, "dressing_table": 1.5}
# room to pull a chair out beyond the drawn (tucked-in) chairs, feet: ~36 in from the table edge in all
PULL_OUT = {"dining_set": 1.5, "round_dining": 1.5}

PRIORITY = ["counter", "bed", "wardrobe", "sofa_set", "dining_set", "round_dining", "sofa", "shower", "bathtub",
            "wc", "vanity", "basin", "sink", "hob", "fridge", "tv_unit", "desk", "dressing_table", "armchair",
            "washing_machine", "shoe_rack", "side_table", "coffee_table", "rug", "plant", "plant_tall"]


def footprint(f: Fixture) -> tuple[float, float, float, float]:
    w, d = (f.w, f.d) if f.rot in (0, 180) else (f.d, f.w)
    return f.cx - w / 2, f.cy - d / 2, f.cx + w / 2, f.cy + d / 2


def _edges(poly, horizontal: bool, tol: float = 0.75):
    """Axis-parallel edges of a room outline: (fixed coordinate, start, end). Works for a room in several
    parts (MultiPolygon) and includes the edges of holes (a column inside the room is a wall too)."""
    rings = []
    for part in getattr(poly, "geoms", [poly]):
        if part.geom_type == "Polygon" and not part.is_empty:
            rings.append(list(part.exterior.coords))
            rings += [list(h.coords) for h in part.interiors]
    out = []
    for pts in rings:
        out += _ring_edges(pts, horizontal, tol)
    return out


def _ring_edges(pts, horizontal: bool, tol: float):
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if horizontal and abs(y1 - y0) <= tol and abs(x1 - x0) > tol:
            out.append(((y0 + y1) / 2, min(x0, x1), max(x0, x1)))
        elif not horizontal and abs(x1 - x0) <= tol and abs(y1 - y0) > tol:
            out.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))
    return out


def snap_to_wall(f: Fixture, poly: Polygon, ppf: float) -> tuple[float, float] | None:
    """Move f so its back edge sits on the facing room edge. Returns the segment it snapped to
    (start, end along the wall) or None."""
    side = SIDE_OF_ROT.get(f.rot, "top")
    x0, y0, x1, y1 = footprint(f)
    gap = WALL_GAP.get(f.icon, 0.05) * ppf
    reach_out, reach_in = 1.5 * ppf, 0.6 * ppf               # how far the face may be from the back edge
    horizontal = side in ("top", "bottom")
    lo, hi = (x0, x1) if horizontal else (y0, y1)
    back = {"top": y0, "bottom": y1, "left": x0, "right": x1}[side]
    best = None
    for c, s0, s1 in _edges(poly, horizontal):
        overlap = min(hi, s1) - max(lo, s0)
        if overlap < 0.3 * (hi - lo):
            continue
        # the face must be behind the item (outside its footprint), within reach
        dist = (back - c) if side in ("top", "left") else (c - back)
        if -reach_in <= dist <= reach_out and (best is None or abs(dist) < abs(best[0])):
            best = (dist, c, s0, s1)
    if best is None:
        return None
    _, c, s0, s1 = best
    if side == "top":
        f.cy += (c + gap) - y0
    elif side == "bottom":
        f.cy += (c - gap) - y1
    elif side == "left":
        f.cx += (c + gap) - x0
    else:
        f.cx += (c - gap) - x1
    return s0, s1


def door_keepouts(doors: list[Door], ppf: float) -> list[Polygon]:
    """Door swings (quarter discs) and the walking zone in front of every opening (both sides)."""
    out = []
    for d in doors:
        if d.hinge and d.swing:
            hx, hy = d.hinge
            r = d.width
            pts = [(hx, hy)]
            if d.orient == "h":
                along = 1 if abs(hx - d.x0) <= abs(hx - d.x1) else -1
                a0, a1 = (0 if along > 0 else 180), (90 if d.swing > 0 else 270)
            else:
                along = 1 if abs(hy - d.y0) <= abs(hy - d.y1) else -1
                a0, a1 = (90 if along > 0 else 270), (0 if d.swing > 0 else 180)
            s, e = sorted((a0, a1))
            if e - s > 180:
                s, e = e, s + 360
            for i in range(13):
                a = math.radians(s + (e - s) * i / 12)
                pts.append((hx + r * math.cos(a), hy + r * math.sin(a)))
            out.append(Polygon(pts).buffer(0))
        clear = 0.9 * min(d.width, 3.0 * ppf)                    # a passage in front of the opening
        if d.orient == "h":
            out.append(sbox(d.x0, d.y0 - clear, d.x1, d.y1 + clear))
        else:
            out.append(sbox(d.x0 - clear, d.y0, d.x1 + clear, d.y1))
    return [p for p in out if p.is_valid and p.area > 0]


def front_zone(f: Fixture, ppf: float):
    """The clear floor in front of an item (the side away from its wall)."""
    c = CLEARANCE.get(f.icon)
    if not c:
        return None
    x0, y0, x1, y1 = footprint(f)
    c *= ppf
    side = SIDE_OF_ROT.get(f.rot, "top")
    return {"top": sbox(x0, y1, x1, y1 + c), "bottom": sbox(x0, y0 - c, x1, y0),
            "left": sbox(x1, y0, x1 + c, y1), "right": sbox(x0 - c, y0, x0, y1)}[side]


def _ok(f: Fixture, poly: Polygon, keepouts, placed: list[Fixture], tol: float, use_doors: bool = True,
        zones=None, pull: float = 0.0) -> bool:
    b = sbox(*footprint(f))
    if b.area <= 0:
        return False
    if b.difference(poly.buffer(tol)).area > 0.03 * b.area:
        return False
    # chairs need room to be pulled out: the ring around a dining set stays (mostly) inside the room
    if use_doors and pull > 0:
        ring = b.buffer(pull, join_style=2)
        if ring.difference(poly.buffer(tol)).area > 0.10 * ring.area:
            return False
    if use_doors and f.icon not in ("plant",):
        for k in keepouts:
            if b.intersection(k).area > 0.04 * b.area:
                return False
        for owner, z in zones or []:
            if owner is f or frozenset((f.icon, owner.icon)) in STACKS or f.icon == "side_table":
                continue
            grp = (f.params or {}).get("group")
            if grp and grp == (owner.params or {}).get("group"):
                continue
            if b.intersection(z).area > 0.10 * b.area:
                return False
    for g in placed:
        if frozenset((f.icon, g.icon)) in STACKS or f.icon == g.icon == "counter":
            continue
        o = sbox(*footprint(g))
        inter = b.intersection(o).area
        if inter > 0.06 * min(b.area, o.area):
            return False
    return True


def _shifts(max_px: float, step: float):
    yield 0.0
    n = int(max_px / step)
    for i in range(1, n + 1):
        yield i * step
        yield -i * step


def refine(fixtures: list[Fixture], rooms: list[Room], doors: list[Door], walls: list[Wall], ppf: float,
           max_shift_ft: float = 3.0) -> list[Fixture]:
    if not fixtures or ppf <= 0:
        return fixtures
    polys = {}
    for r in rooms:
        if len(r.polygon) >= 3:
            p = Polygon(r.polygon).buffer(0)
            if p.is_valid and not p.is_empty:
                polys[r.id] = p
    # a room's usable area includes the small closed shapes inside it (a drawn table top or chair seat
    # becomes a tiny region of its own and would otherwise notch the room's outline)
    small = [polys[r.id] for r in rooms if r.id in polys and r.kind in ("closet", "unlabelled")]
    for r in rooms:
        if r.id not in polys or r.kind in ("closet", "unlabelled", "shaft"):
            continue
        p = polys[r.id]
        minx, miny, maxx, maxy = p.bounds
        inner = [q for q in small if q.area < 0.15 * p.area and minx <= q.centroid.x <= maxx
                 and miny <= q.centroid.y <= maxy and q.buffer(1.5).intersects(p)]
        if inner:
            from shapely.ops import unary_union
            polys[r.id] = unary_union([p.buffer(0.8)] + [q.buffer(0.8) for q in inner]).buffer(-0.8)
    keepouts = door_keepouts(doors, ppf)
    # the builder's own symbols (template matches) are certain: placed first, guesses fit around them
    order = sorted(range(len(fixtures)),
                   key=lambda i: (0 if (fixtures[i].params or {}).get("source") == "template" else 1,
                                  PRIORITY.index(fixtures[i].icon) if fixtures[i].icon in PRIORITY else 99, i))
    placed: list[Fixture] = []
    zones: list[tuple[Fixture, object]] = []
    keep: set[int] = set()
    from .icons import standard_size
    moved: dict[str, tuple[float, float]] = {}
    tol = 0.6
    step = ppf / 12.0                                          # one inch
    for i in order:
        f = fixtures[i]
        poly = polys.get(f.room_id)
        if f.icon is None or poly is None:
            keep.add(i)
            continue
        grp = (f.params or {}).get("group")
        if grp in moved and f.icon != "bed":
            f.cx += moved[grp][0]
            f.cy += moved[grp][1]
        # standard real-world size (a bed drawn with its bedspread still reads as a real bed);
        # the back edge stays where it was
        sw, sd = standard_size(f.icon, f.w / ppf, f.d / ppf)
        if f.icon in FLOATING:                     # no wall behind it: shrink about the centre
            f.w, f.d = sw * ppf, sd * ppf
        elif abs(sw * ppf - f.w) > 1e-6 or abs(sd * ppf - f.d) > 1e-6:
            side0 = SIDE_OF_ROT.get(f.rot, "top")
            x0, y0, x1, y1 = footprint(f)
            back = {"top": y0, "bottom": y1, "left": x0, "right": x1}[side0]
            f.w, f.d = sw * ppf, sd * ppf
            if side0 == "top":
                f.cy = back + f.d / 2
            elif side0 == "bottom":
                f.cy = back - f.d / 2
            elif side0 == "left":
                f.cx = back + f.d / 2
            else:
                f.cx = back - f.d / 2
        start = (f.cx, f.cy)
        seg = None if f.icon in FLOATING else snap_to_wall(f, poly, ppf)
        side = SIDE_OF_ROT.get(f.rot, "top")
        axes = [("x" if side in ("top", "bottom") else "y")] if f.icon not in FLOATING else ["x", "y"]
        placed_ok = False
        minx, miny, maxx, maxy = poly.bounds
        for use_doors in (True, False):
            for axis in axes:
                base = (f.cx, f.cy)
                # search at least 3 ft, and up to half the room's length along that axis
                reach = max(max_shift_ft * ppf, 0.5 * ((maxx - minx) if axis == "x" else (maxy - miny)))
                for s in _shifts(reach, step):
                    f.cx, f.cy = (base[0] + s, base[1]) if axis == "x" else (base[0], base[1] + s)
                    if _ok(f, poly, keepouts, placed, tol, use_doors, zones, PULL_OUT.get(f.icon, 0.0) * ppf):
                        placed_ok = True
                        break
                if placed_ok:
                    break
                f.cx, f.cy = base
            if placed_ok:
                break
        if not placed_ok:
            # can't be placed cleanly: keep it only if it mostly lies in its room
            f.cx, f.cy = start
            b = sbox(*footprint(f))
            if b.area <= 0 or b.intersection(poly).area < 0.8 * b.area:
                continue
        # alignment: centre on the wall segment when already close to it
        if seg and f.icon in CENTRE_ON_WALL:
            mid = (seg[0] + seg[1]) / 2
            cur = f.cx if side in ("top", "bottom") else f.cy
            if abs(cur - mid) <= 0.6 * ppf:
                old = (f.cx, f.cy)
                if side in ("top", "bottom"):
                    f.cx = mid
                else:
                    f.cy = mid
                if not _ok(f, poly, keepouts, placed, tol, True, zones):
                    f.cx, f.cy = old
        f.cx = round(f.cx / step) * step
        f.cy = round(f.cy / step) * step
        if f.icon == "bed" and grp:
            moved[grp] = (f.cx - start[0], f.cy - start[1])
        f.cx, f.cy = round(f.cx, 2), round(f.cy, 2)
        placed.append(f)
        z = front_zone(f, ppf)
        if z is not None:
            zones.append((f, z))
        keep.add(i)
    return [fixtures[i] for i in range(len(fixtures)) if i in keep]
