"""
The vector scene: single source of truth between detection and rendering (plan §2).

Detection writes it, rendering only reads it. All coordinates are ORIGINAL-image pixels (floats,
after deskew), so the scene, the QA and the debug overlays share one frame. A reviewer can edit
scene.json (fix a label or a dimension, set "verified": true) and re-render without re-detecting.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

SCENE_VERSION = 1


def _plain(o):
    """json default: NumPy scalars / arrays (from OpenCV results) as plain Python values."""
    if hasattr(o, "item") and getattr(o, "ndim", 0) == 0:
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _dim_feet(text: str | None) -> tuple[float | None, float | None]:
    """12'0"X14'0" -> (12.0, 14.0); 5'0" WIDE -> (5.0, None)."""
    import re
    if not text:
        return None, None
    vals = [int(f) + int(i) / 12 for f, i in re.findall(r"(\d+)'(\d+)\"", text)]
    return (vals[0] if vals else None), (vals[1] if len(vals) > 1 else None)


@dataclass
class Wall:
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "inner"          # outer | inner | thin

    @property
    def thickness(self) -> float:
        return min(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def orient(self) -> str:
        return "h" if (self.x1 - self.x0) >= (self.y1 - self.y0) else "v"


@dataclass
class Window:
    x0: float
    y0: float
    x1: float
    y1: float
    orient: str = "h"


@dataclass
class Door:
    x0: float                    # the gap rectangle (inside the wall band)
    y0: float
    x1: float
    y1: float
    orient: str = "h"            # orientation of the WALL the gap is in
    hinge: list[float] | None = None      # [x, y] jamb the leaf turns on
    swing: int = 0               # +1 / -1: side of the wall the leaf opens into (+ = +y for "h", +x for "v")
    detected: bool = False       # leaf / arc found in the original
    inferred: bool = False       # hinge + swing guessed (door_swings = "inferred")
    entrance: bool = False

    @property
    def width(self) -> float:
        return (self.x1 - self.x0) if self.orient == "h" else (self.y1 - self.y0)


@dataclass
class TextBlock:
    id: str
    label: str | None = None
    label_box: list[float] | None = None          # [x0, y0, x1, y1]
    label_conf: float = 0.0
    label_raw: list[str] = field(default_factory=list)
    dim: str | None = None
    dim_box: list[float] | None = None
    dim_conf: float = 0.0
    dim_raw: list[str] = field(default_factory=list)
    dim_alternatives: list[str] = field(default_factory=list)
    vertical: bool = False
    rotation: str = "ccw"                          # vertical text: "cw" reads top->bottom, "ccw" bottom->top
    room_id: str | None = None
    verified: bool = False                         # set by a person in review: trust the text as is
    flags: list[str] = field(default_factory=list)

    def box(self) -> list[float] | None:
        boxes = [b for b in (self.label_box, self.dim_box) if b]
        if not boxes:
            return None
        return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


@dataclass
class Room:
    id: str
    polygon: list[list[float]]
    kind: str = "room"           # room | outdoor | service | passage | shaft | unlabelled
    area_px: float = 0.0
    text_ids: list[str] = field(default_factory=list)


@dataclass
class Fixture:
    """Either an icon from the library (icon + centre + size + rotation) or a traced shape."""
    room_id: str | None
    outline: list[list[float]] = field(default_factory=list)          # traced: filled silhouette
    details: list[list[list[float]]] = field(default_factory=list)   # traced: internal strokes
    icon: str | None = None                       # icons.ICONS name
    cx: float = 0.0
    cy: float = 0.0
    w: float = 0.0                                # px along the wall it backs onto
    d: float = 0.0                                # px away from that wall
    rot: int = 0                                  # 0 wall above, 90 right, 180 below, 270 left
    params: dict = field(default_factory=dict)


@dataclass
class Symbol:
    kind: str                    # entrance | north | shaft
    polygon: list[list[float]]
    angle: float = 0.0


@dataclass
class Scene:
    width: float
    height: float
    engine_version: str = ""
    profile: str = "generic"
    mode: str = "vector"         # vector (A) | raster (B)
    deskew_deg: float = 0.0
    plan_bbox: list[float] | None = None
    px_per_ft: float | None = None
    walls: list[Wall] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    doors: list[Door] = field(default_factory=list)
    rooms: list[Room] = field(default_factory=list)
    texts: list[TextBlock] = field(default_factory=list)
    fixtures: list[Fixture] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    removed_text: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    reviewed: bool = False       # a person checked and corrected this scene: all text counts as verified
    version: int = SCENE_VERSION

    # ------------------------------------------------------------------ helpers
    def room(self, rid: str | None) -> Room | None:
        return next((r for r in self.rooms if r.id == rid), None)

    def text(self, tid: str) -> TextBlock | None:
        return next((t for t in self.texts if t.id == tid), None)

    def spec(self) -> dict[str, Any]:
        """Same shape as spec.PlanSpec, built from the OCR'd scene instead of a model."""
        from .text import count_rooms

        rooms = [{"label": t.label or "", "dimension": t.dim or ""} for t in self.texts if t.label or t.dim]
        beds, toilets, extras = count_rooms([t.label for t in self.texts if t.label])
        unread = [t for t in self.texts if t.label is None and t.dim is None]
        return {"rooms": rooms, "bedrooms": beds, "toilets": toilets, "extras": extras,
                "has_entrance_marker": any(s.kind == "entrance" for s in self.symbols),
                "has_north_arrow": any(s.kind == "north" for s in self.symbols),
                "text_to_remove": list(self.removed_text),
                "readable": bool(rooms) and not unread}

    def room_schedule(self) -> list[dict[str, Any]]:
        """Rooms with their area (a CAD "room schedule"): from the written dimension when the room has
        one ("dimension": 12'0"X14'0" -> 168 sq.ft), else measured on the drawing at the plan scale
        ("drawing", rounded). Balconies and utilities count separately from the carpet area."""
        from .render import room_kinds
        kinds = room_kinds(self)
        ppf = float(self.px_per_ft or self.metrics.get("render_px_per_ft") or 0.0)
        out = []
        for r in self.rooms:
            if r.kind in ("closet", "shaft", "drop", "passage") or not r.text_ids:
                continue
            blocks = [self.text(t) for t in r.text_ids if self.text(t)]
            labels = [b.label for b in blocks if b and b.label]
            dims = [b.dim for b in blocks if b and b.dim]
            area, source = None, None
            if len(blocks) == 1 and dims:
                a, b_ = _dim_feet(dims[0])
                if a and b_:
                    area, source = round(a * b_, 1), "dimension"
            if area is None and ppf > 0 and len(r.polygon) >= 3:
                from .scale import poly_area
                area, source = round(poly_area(r.polygon) / (ppf * ppf)), "drawing"
            out.append({"room_id": r.id, "labels": labels, "dimensions": dims, "type": kinds.get(r.id),
                        "area_sqft": area, "area_source": source,
                        "carpet": kinds.get(r.id) not in ("balcony", "utility")})
        return out

    # ------------------------------------------------------------------ json
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, ensure_ascii=False, default=_plain)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Scene":
        kinds = {"walls": Wall, "windows": Window, "doors": Door, "rooms": Room, "texts": TextBlock,
                 "fixtures": Fixture, "symbols": Symbol}
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        for key, typ in kinds.items():
            names = {f.name for f in fields(typ)}
            kw[key] = [typ(**{k: v for k, v in item.items() if k in names}) for item in d.get(key) or []]
        return cls(**kw)

    @classmethod
    def from_json(cls, text: str) -> "Scene":
        return cls.from_dict(json.loads(text))
