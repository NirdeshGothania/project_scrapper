"""
Hatch patterns for floor finishes - PAT semantics, as CAD programs (and CADCraft) define them.

A pattern is a set of line families. Each family has an angle, an origin, a delta (shift ALONG the line
from one line to the next, spacing ACROSS to the next line) and a dash list (positive = dash, negative =
gap, 0 = dot); an empty list is a continuous line. `hatch()` lays every family over a polygon and clips
it, returning straight segments for the PNG / SVG / DXF writers.

The ANSI / NET / SQUARE / BRICK / DOTS / LINE definitions follow CADCraft's standard library
(github.com/storytold/cadcraft, crates/doc/src/library.rs, MIT OR Apache-2.0: "industry-common names,
our own dash/spacing values"); units here are feet. The HM-* patterns are Homish's own floor finishes:
staggered planks, square tiles, decking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from shapely.geometry import LineString, Polygon


@dataclass(frozen=True)
class PatternLine:
    angle: float                         # degrees, counter-clockwise from +x
    origin: tuple[float, float]
    delta: tuple[float, float]           # (shift along the line, spacing across), pattern units
    dashes: tuple[float, ...] = ()


@dataclass(frozen=True)
class Pattern:
    name: str
    description: str
    lines: tuple[PatternLine, ...] = field(default_factory=tuple)


def pl(angle, origin, delta, dashes=()) -> PatternLine:
    return PatternLine(float(angle), (float(origin[0]), float(origin[1])), (float(delta[0]), float(delta[1])),
                       tuple(float(x) for x in dashes))


PATTERNS: dict[str, Pattern] = {p.name: p for p in (
    # --- CADCraft standard library (values as in crates/doc/src/library.rs; 1 unit = 1 ft here) ---
    Pattern("ANSI31", "Iron, brick, stone masonry", (pl(45, (0, 0), (0, 0.125)),)),
    Pattern("ANSI37", "Lead, zinc, magnesium", (pl(45, (0, 0), (0, 0.125)), pl(135, (0, 0), (0, 0.125)))),
    Pattern("LINE", "Parallel horizontal lines", (pl(0, (0, 0), (0, 0.125)),)),
    Pattern("NET", "Horizontal / vertical grid", (pl(0, (0, 0), (0, 0.125)), pl(90, (0, 0), (0, 0.125)))),
    Pattern("SQUARE", "Small aligned squares", (pl(0, (0, 0), (0, 0.125), (0.125, -0.125)),
                                                pl(90, (0, 0), (0, 0.125), (0.125, -0.125)))),
    Pattern("BRICK", "Brick or masonry-type surface", (pl(0, (0, 0), (0, 0.25)),
                                                       pl(90, (0, 0), (0, 0.5), (0.25, -0.25)),
                                                       pl(90, (0.25, 0), (0, 0.5), (-0.25, 0.25)))),
    Pattern("DOTS", "A series of dots", (pl(0, (0, 0), (0.03125, 0.0625), (0, -0.0625)),)),
    # --- Homish floor finishes (feet) ---
    # 6" boards along x, butt joints every 4 ft, staggered by a third of a board length row to row
    Pattern("HM-PLANK", "Wood planks, staggered joints", (pl(0, (0, 0), (0, 0.5)),
                                                          pl(90, (0, 0), (0.5, 4.0 / 3.0), (0.5, -1.0)))),
    Pattern("HM-TILE12", "12 inch square tiles", (pl(0, (0, 0), (0, 1.0)), pl(90, (0, 0), (0, 1.0)))),
    Pattern("HM-TILE24", "24 inch square tiles", (pl(0, (0, 0), (0, 2.0)), pl(90, (0, 0), (0, 2.0)))),
    Pattern("HM-DECK", "Deck boards with joints", (pl(0, (0, 0), (0, 0.4)),
                                                   pl(90, (0, 0), (0.4, 3.0), (0.4, -0.8)))),
)}


def hatch(pattern: str | Pattern, polygon: list[list[float]] | Polygon, scale: float, angle: float = 0.0,
          origin: tuple[float, float] = (0.0, 0.0), max_lines: int = 4000) -> list[tuple[tuple[float, float],
                                                                                            tuple[float, float]]]:
    """Segments of `pattern` clipped to `polygon`. scale: drawing units per pattern unit (px per ft);
    angle: extra rotation (degrees, counter-clockwise in a y-up frame); origin: pattern origin."""
    pat = PATTERNS[pattern] if isinstance(pattern, str) else pattern
    poly = polygon if isinstance(polygon, Polygon) else Polygon(polygon)
    poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0 or scale <= 0:
        return []
    minx, miny, maxx, maxy = poly.bounds
    corners = [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)]
    diag = math.hypot(maxx - minx, maxy - miny) + 1.0
    out = []
    count = 0
    for fam in pat.lines:
        a = math.radians(fam.angle + angle)
        ux, uy = math.cos(a), math.sin(a)                      # along the line
        nx, ny = -uy, ux                                         # across
        ra = math.radians(angle)
        ox = origin[0] + (fam.origin[0] * math.cos(ra) - fam.origin[1] * math.sin(ra)) * scale
        oy = origin[1] + (fam.origin[0] * math.sin(ra) + fam.origin[1] * math.cos(ra)) * scale
        shift, spacing = fam.delta[0] * scale, fam.delta[1] * scale
        if abs(spacing) < 1e-9:
            continue
        offs = [((cx - ox) * nx + (cy - oy) * ny) / spacing for cx, cy in corners]
        k0, k1 = math.floor(min(offs)) - 1, math.ceil(max(offs)) + 1
        dashes = fam.dashes
        period = sum(abs(x) for x in dashes) * scale
        for k in range(k0, k1 + 1):
            bx = ox + k * (shift * ux + spacing * nx)
            by = oy + k * (shift * uy + spacing * ny)
            # parameter of the bbox centre along the line, to make a segment long enough
            tc = ((minx + maxx) / 2 - bx) * ux + ((miny + maxy) / 2 - by) * uy
            p0 = (bx + (tc - diag) * ux, by + (tc - diag) * uy)
            p1 = (bx + (tc + diag) * ux, by + (tc + diag) * uy)
            clipped = poly.intersection(LineString([p0, p1]))
            for part in getattr(clipped, "geoms", [clipped]):
                if part.is_empty or part.geom_type != "LineString":
                    continue
                (sx, sy), (ex, ey) = part.coords[0], part.coords[-1]
                if not dashes or period <= 0:
                    out.append(((sx, sy), (ex, ey)))
                    count += 1
                else:
                    t_start = (sx - bx) * ux + (sy - by) * uy
                    t_end = (ex - bx) * ux + (ey - by) * uy
                    if t_end < t_start:
                        t_start, t_end = t_end, t_start
                    t = math.floor(t_start / period) * period
                    while t < t_end and count < max_lines:
                        for dsh in dashes:
                            ln = abs(dsh) * scale
                            if dsh >= 0:
                                a0, a1 = max(t, t_start), min(t + max(ln, 0.02 * scale), t_end)
                                if a1 > a0:
                                    out.append(((bx + a0 * ux, by + a0 * uy), (bx + a1 * ux, by + a1 * uy)))
                                    count += 1
                            t += ln
                if count >= max_lines:
                    return out
    return out


def floor_pattern_for(kind: str) -> str | None:
    return {"bedroom": "HM-PLANK", "servant": "HM-PLANK", "study": "HM-PLANK", "toilet": "HM-TILE12",
            "kitchen": "HM-TILE12", "utility": "HM-TILE12", "balcony": "HM-DECK"}.get(kind)
