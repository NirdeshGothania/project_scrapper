"""Debug overlays (plan §6): one PNG per stage, drawn at 2x the original for legibility."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from .scene import Scene

S = 2.0


def _faded(img1x: np.ndarray) -> np.ndarray:
    up = cv2.resize(img1x, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(up, 0.35, np.full_like(up, 255), 0.65, 0)


def _p(x, y):
    return int(round(x * S)), int(round(y * S))


def walls(img1x, scene: Scene) -> np.ndarray:
    v = _faded(img1x)
    col = {"outer": (0, 0, 200), "inner": (200, 0, 0), "thin": (0, 150, 0)}
    for w in scene.walls:
        cv2.rectangle(v, _p(w.x0, w.y0), _p(w.x1, w.y1), col.get(w.kind, (0, 0, 0)), -1)
    return v


def openings(img1x, scene: Scene) -> np.ndarray:
    v = walls(img1x, scene)
    for w in scene.windows:
        cv2.rectangle(v, _p(w.x0, w.y0), _p(w.x1, w.y1), (255, 140, 0), -1)
    for d in scene.doors:
        c = (0, 170, 0) if d.detected else (0, 200, 255) if d.inferred else (200, 0, 200)
        cv2.rectangle(v, _p(d.x0, d.y0), _p(d.x1, d.y1), c, 2)
        if d.hinge:
            cv2.circle(v, _p(*d.hinge), 4, c, -1)
        if d.entrance:
            cv2.putText(v, "ENTRANCE", _p(d.x0, d.y1 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    return v


def rooms(img1x, scene: Scene) -> np.ndarray:
    v = _faded(img1x)
    rnd = random.Random(3)
    over = v.copy()
    for r in scene.rooms:
        if len(r.polygon) < 3:
            continue
        c = (rnd.randint(60, 230), rnd.randint(60, 230), rnd.randint(60, 230))
        pts = np.array([_p(*p) for p in r.polygon], np.int32)
        cv2.fillPoly(over, [pts], c)
    v = cv2.addWeighted(over, 0.45, v, 0.55, 0)
    for r in scene.rooms:
        if len(r.polygon) < 3:
            continue
        pts = np.array([_p(*p) for p in r.polygon], np.int32)
        cv2.polylines(v, [pts], True, (40, 40, 40), 1)
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        labels = ",".join((scene.text(t).label or "") for t in r.text_ids if scene.text(t))
        cv2.putText(v, f"{r.id}:{r.kind}", (int(cx) - 30, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        if labels:
            cv2.putText(v, labels[:30], (int(cx) - 30, int(cy) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 160), 1)
    return v


def text(img1x, scene: Scene) -> np.ndarray:
    v = cv2.resize(img1x, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    for t in scene.texts:
        for s, box, conf in ((t.label, t.label_box, t.label_conf), (t.dim, t.dim_box, t.dim_conf)):
            if not box:
                continue
            c = (0, 160, 0) if conf >= 0.8 else (0, 160, 255) if conf >= 0.5 else (0, 0, 230)
            if t.flags and s == t.dim:
                c = (0, 0, 230)
            cv2.rectangle(v, _p(box[0], box[1]), _p(box[2], box[3]), c, 1)
            cv2.putText(v, f"{s} {conf:.2f}", _p(box[0], box[1] - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.33, c, 1)
    return v


def diff(scene: Scene, wall_mask: np.ndarray, k: float) -> np.ndarray:
    from .walls import rasterize

    vec = rasterize(scene.walls, wall_mask.shape, scale=k)
    small = lambda m: cv2.resize(m * 255, None, fx=S / k, fy=S / k, interpolation=cv2.INTER_AREA) > 100  # noqa: E731
    o, n = small(wall_mask), small(vec)
    v = np.full(o.shape + (3,), 255, np.uint8)
    v[o & ~n] = (0, 0, 230)          # original only: red
    v[n & ~o] = (0, 170, 0)          # redraw only: green
    v[o & n] = (0, 200, 230)         # both: yellow
    return v


def write(folder: Path, images: dict[str, np.ndarray]):
    folder.mkdir(parents=True, exist_ok=True)
    for name, im in images.items():
        if im is not None:
            cv2.imwrite(str(folder / f"{name}.png"), im)
