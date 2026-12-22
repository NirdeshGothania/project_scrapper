"""
Room labels for the 3D views: readable names, placement on the visible part of the room, and "cards".

A label is drawn as a small rounded card (white, soft drop shadow, hairline border) with a colour dot for the
room type, the room name in Inter SemiBold and its size underneath in Inter Regular. Cards float over the
scene like map callouts, so a label is never lost behind a wall: when its spot on the floor is hidden from
the camera it moves to the nearest visible part of its own room, and cards that would overlap are nudged
apart.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------------------------- text
_WORDS = {
    "TOI": "Toilet", "TOIL": "Toilet", "TLT": "Toilet", "WC": "WC", "BATH": "Bath", "PWD": "Powder",
    "KIT": "Kitchen", "KITCH": "Kitchen", "LIV": "Living", "DIN": "Dining", "DRG": "Drawing",
    "BAL": "Balcony", "BALC": "Balcony", "BALCONY": "Balcony", "UTL": "Utility", "UTIL": "Utility",
    "M": "Master", "MSTR": "Master", "MAS": "Master", "RM": "Room", "BR": "Bedroom", "BED": "Bed",
    "SERV": "Servant", "SER": "Servant", "STD": "Study", "PASS": "Passage", "STR": "Store",
    "DRESS": "Dress", "DRS": "Dress", "AWD": "AWD", "WIC": "Walk-in Closet", "OTS": "OTS", "AC": "AC",
    "TERR": "Terrace", "LOBBY": "Lobby", "FAM": "Family", "GUEST": "Guest",
}
_KEEP_UPPER = {"WC", "AWD", "OTS", "AC", "II", "III", "IV", "BHK"}


def pretty_name(label: str) -> str:
    """'MASTER BED RM.' -> 'Master Bedroom', 'TOI.' -> 'Toilet', 'BED ROOM 2' -> 'Bedroom 2'."""
    s = re.sub(r"[._]+", " ", (label or "").upper())
    s = re.sub(r"(?<=[A-Z])\s*-\s*(?=\d)", " ", s)              # BEDROOM-2 -> BEDROOM 2
    s = re.sub(r"\bBED\s*(ROOM|RM)\b", "BEDROOM", s)
    toks = [t for t in re.split(r"\s+", s.strip()) if t]
    out = []
    for t in toks:
        if t in _WORDS:
            out.append(_WORDS[t])
        elif t in _KEEP_UPPER or any(c.isdigit() for c in t):
            out.append(t)
        else:
            out.append(t.capitalize())
    # "Bed" alone after Master / Guest reads as bedroom ("M. BED" -> "Master Bedroom")
    out = ["Bedroom" if w == "Bed" else w for w in out]
    name = " ".join(out)
    return re.sub(r"\s+", " ", name).strip()


def pretty_dim(dim: str) -> str:
    """12'0"X14'0" -> 12'0" × 14'0";  3'7" WIDE -> 3'7" wide."""
    s = (dim or "").strip()
    s = re.sub(r"\s*[xX×]\s*", " × ", s)
    s = re.sub(r"\bWIDE\b", "wide", s, flags=re.I)
    return s


# accent colour of the dot per room type (sRGB)
ACCENT = {
    "bedroom": (46, 170, 132), "living": (66, 133, 214), "dining": (139, 101, 206), "kitchen": (232, 136, 50),
    "toilet": (40, 163, 196), "utility": (128, 138, 150), "balcony": (120, 170, 60), "foyer": (92, 106, 196),
    "study": (198, 92, 140), "servant": (168, 124, 84), "other": (150, 150, 150),
}

INK = (28, 33, 39)
INK_SOFT = (96, 106, 118)


def font_set(fonts) -> tuple[str | None, str | None]:
    """(semibold, regular) from the (bold, regular) pair: Inter-SemiBold next to Inter-Bold if present."""
    if not fonts:
        return None, None
    bold, regular = fonts
    semi = bold.replace("-Bold", "-SemiBold") if bold else None
    return (semi if semi and os.path.isfile(semi) else bold), regular


# ---------------------------------------------------------------------------------------------- placement
@dataclass
class Placed:
    name: str
    dim: str
    kind: str
    x: float                 # card centre, output pixels
    y: float


def visible_spot(x: float, y: float, room_mask: np.ndarray | None, min_clear: float) -> tuple[float, float]:
    """The anchor itself when it lies on the room's visible floor, else the nearest visible point of the room
    that has some clearance from its edges (so the card sits inside the room, not on its wall)."""
    if room_mask is None or not room_mask.any():
        return x, y
    H, W = room_mask.shape
    ix, iy = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
    dt = cv2.distanceTransform(room_mask.astype(np.uint8), cv2.DIST_L2, 3)
    need = min(min_clear, 0.85 * float(dt.max()))       # small rooms: close to their middle
    if dt[iy, ix] >= need:
        return x, y
    ys, xs = np.nonzero(dt >= need)
    k = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
    return float(xs[k]), float(ys[k])


def _overlap(a, b, pad):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


# ---------------------------------------------------------------------------------------------- drawing
def draw_cards(pil, items: list[Placed], fonts, long_edge: int | None = None):
    """Draw the label cards on `pil` (RGB, modified in place). Returns the card boxes."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    if not items:
        return []
    L = long_edge or max(pil.width, pil.height)
    sn, sd = max(12, round(L * 0.0142)), max(10, round(L * 0.0112))
    semi, regular = font_set(fonts)
    try:
        fn = ImageFont.truetype(semi, sn)
        fd = ImageFont.truetype(regular, sd)
    except (OSError, TypeError, AttributeError):
        fn = fd = ImageFont.load_default()
    meas = ImageDraw.Draw(pil)
    padx, pady, gap = round(sn * 0.62), round(sn * 0.40), round(sn * 0.16)
    dot = round(sn * 0.30)
    boxes, plans = [], []
    for it in items:
        nb = meas.textbbox((0, 0), it.name, font=fn) if it.name else (0, 0, 0, 0)
        db = meas.textbbox((0, 0), it.dim, font=fd) if it.dim else (0, 0, 0, 0)
        nw, nh = nb[2] - nb[0], (sn if it.name else 0)
        dw, dh = db[2] - db[0], (sd if it.dim else 0)
        head_w = nw + ((dot * 2 + round(sn * 0.38)) if it.name else 0)
        w = max(head_w, dw) + 2 * padx
        h = nh + dh + (gap if (it.name and it.dim) else 0) + 2 * pady
        # nudge apart: the first free spot among small moves around the wanted centre
        step = h * 0.55
        cands = [(0, 0)] + [(dx * step, dy * step) for r in (1, 2, 3)
                             for dx, dy in ((0, -r), (0, r), (-1.6 * r, 0), (1.6 * r, 0),
                                            (-1.2 * r, -r), (1.2 * r, -r), (-1.2 * r, r), (1.2 * r, r))]
        chosen = None
        for ox, oy in cands:
            cx = float(np.clip(it.x + ox, w / 2 + 2, pil.width - w / 2 - 2))
            cy = float(np.clip(it.y + oy, h / 2 + 2, pil.height - h / 2 - 2))
            bx = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            if not any(_overlap(bx, b, 4) for b in boxes):
                chosen = bx
                break
        if chosen is None:
            cx, cy = it.x, it.y
            chosen = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        boxes.append(chosen)
        plans.append((it, chosen, nb, db, nw, dw, head_w))

    rad = round(sn * 0.42)
    # soft drop shadow, then the cards, composited once each
    sh = Image.new("L", pil.size, 0)
    ds = ImageDraw.Draw(sh)
    off = max(1, round(sn * 0.12))
    for _, b, *_ in plans:
        ds.rounded_rectangle((b[0], b[1] + off, b[2], b[3] + off), rad, fill=70)
    sh = sh.filter(ImageFilter.GaussianBlur(max(1.5, sn * 0.28)))
    base = pil.convert("RGBA")
    base.alpha_composite(Image.merge("RGBA", (*[Image.new("L", pil.size, 20)] * 3, sh)))
    card = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    dc = ImageDraw.Draw(card)
    for _, b, *_ in plans:
        dc.rounded_rectangle(b, rad, fill=(255, 255, 255, 242), outline=(214, 218, 224, 255), width=1)
    base.alpha_composite(card)
    d = ImageDraw.Draw(base)
    for it, b, nb, db, nw, dw, head_w in plans:
        w = b[2] - b[0]
        y = b[1] + pady
        if it.name:
            x = b[0] + (w - head_w) / 2
            cy = y + sn * 0.55
            col = ACCENT.get(it.kind, ACCENT["other"])
            d.ellipse((x, cy - dot, x + 2 * dot, cy + dot), fill=col)
            d.text((x + 2 * dot + round(sn * 0.38) - nb[0], y - nb[1] + (sn - (nb[3] - nb[1])) / 2), it.name,
                   font=fn, fill=INK)
            y += sn + gap
        if it.dim:
            d.text((b[0] + (w - dw) / 2 - db[0], y - db[1] + (sd - (db[3] - db[1])) / 2), it.dim, font=fd,
                   fill=INK_SOFT)
    pil.paste(base.convert("RGB"))
    return boxes


def draw_badge(pil, title: str, note: str, fonts):
    """Top-left corner tag: a dark pill with the view name and, beside it, a grey note."""
    from PIL import ImageDraw, ImageFont
    L = max(pil.width, pil.height)
    st, sn = max(10, round(L * 0.0105)), max(10, round(L * 0.0105))
    semi, regular = font_set(fonts)
    try:
        ft = ImageFont.truetype(semi, st)
        fn = ImageFont.truetype(regular, sn)
    except (OSError, TypeError, AttributeError):
        ft = fn = ImageFont.load_default()
    d = ImageDraw.Draw(pil)
    m = round(L * 0.022)
    tb = d.textbbox((0, 0), title, font=ft)
    px, py = round(st * 0.85), round(st * 0.5)
    w, h = tb[2] - tb[0] + 2 * px, st + 2 * py
    d.rounded_rectangle((m, m, m + w, m + h), h // 2, fill=INK)
    d.text((m + px - tb[0], m + py - tb[1] + (st - (tb[3] - tb[1])) / 2), title, font=ft, fill=(255, 255, 255))
    if note:
        nb = d.textbbox((0, 0), note, font=fn)
        d.text((m + w + round(st * 0.7) - nb[0], m + py - nb[1] + (sn - (nb[3] - nb[1])) / 2), note, font=fn,
               fill=INK_SOFT)
