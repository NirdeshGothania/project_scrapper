"""
S7 Text: OCR, correction, pairing.

The tiny (7-9 px) text on 99acres plans is read several times (different scales, sharpened,
rotated for vertical text) and the readings vote. Labels are corrected only against a room
lexicon (edit distance <= 1 per short word); dimensions go through a feet/inch grammar that lists
every valid reading, and the room geometry (scale.py) picks between them. Nothing is guessed: an
unresolved reading keeps a low confidence and sends the plan to review.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from .normalise import ocr_variant

# ---------------------------------------------------------------------------------------------- lexicon
# canonical word -> accepted spellings (all uppercase letters only)
LEXICON: dict[str, list[str]] = {
    "MASTER": ["MASTER", "MSTR"], "BED": ["BED"], "BEDROOM": ["BEDROOM"], "ROOM": ["ROOM"], "RM": ["RM"],
    "TOI": ["TOI"], "TOILET": ["TOILET"], "BATH": ["BATH"], "BATHROOM": ["BATHROOM"], "WC": ["WC"],
    "POWDER": ["POWDER"], "KITCHEN": ["KITCHEN"], "KIT": ["KIT"], "LIVING": ["LIVING"], "DINING": ["DINING"],
    "DRAWING": ["DRAWING"], "HALL": ["HALL"], "FOYER": ["FOYER"], "LOBBY": ["LOBBY"], "ENTRANCE": ["ENTRANCE"],
    "ENTRY": ["ENTRY"], "PASSAGE": ["PASSAGE"], "BALCONY": ["BALCONY"], "BAL": ["BAL"], "DECK": ["DECK"],
    "TERRACE": ["TERRACE"], "SIT": ["SIT"], "OUT": ["OUT"], "SITOUT": ["SITOUT"], "VERANDAH": ["VERANDAH", "VERANDA"],
    "UTILITY": ["UTILITY"], "UTILITIES": ["UTILITIES"], "WASH": ["WASH"], "AREA": ["AREA"], "SERVICE": ["SERVICE"],
    "STUDY": ["STUDY"], "OFFICE": ["OFFICE"], "SERVANT": ["SERVANT"], "MAID": ["MAID"], "MAIDS": ["MAIDS"],
    "STAFF": ["STAFF"], "POOJA": ["POOJA"], "PUJA": ["PUJA"], "PRAYER": ["PRAYER"], "STORE": ["STORE"],
    "DRESS": ["DRESS"], "DRESSING": ["DRESSING"], "WARDROBE": ["WARDROBE"], "FAMILY": ["FAMILY"],
    "LOUNGE": ["LOUNGE"], "GUEST": ["GUEST"], "KIDS": ["KIDS"], "CHILDREN": ["CHILDREN"], "PANTRY": ["PANTRY"],
    "LAUNDRY": ["LAUNDRY"], "OPEN": ["OPEN"], "SPACE": ["SPACE"], "GARDEN": ["GARDEN"], "PORCH": ["PORCH"],
    "LIFT": ["LIFT"], "STAIRCASE": ["STAIRCASE"], "STAIR": ["STAIR"], "DUCT": ["DUCT"], "SHAFT": ["SHAFT"],
    "OTS": ["OTS"], "UP": ["UP"], "DN": ["DN"], "HOME": ["HOME"], "THEATRE": ["THEATRE"], "GYM": ["GYM"],
    "LIBRARY": ["LIBRARY"], "MEDIA": ["MEDIA"], "WIDE": ["WIDE"], "WD": ["WD"], "COMMON": ["COMMON"],
    "CAR": ["CAR"], "PARKING": ["PARKING"], "COURT": ["COURT"], "YARD": ["YARD"], "M": ["M"],
}
ABBREV = {"TOI", "RM", "WD", "BAL", "KIT", "DN"}
# Builders print these abbreviations with a full stop ("TOI.", "BED RM.", "3'7\" WD."); OCR drops it
# most of the time, so it is restored by convention.
ABBREV_DOTS = True
NON_ROOM_WORDS = {"WD", "WIDE", "M", "UP", "DN", "AREA", "OPEN", "SPACE"}   # can't be a label on their own
_SPELLINGS = [(canon, sp) for canon, sps in LEXICON.items() for sp in sps]
_BY_LEN: dict[int, list[tuple[str, str]]] = {}
for _c, _s in _SPELLINGS:
    _BY_LEN.setdefault(len(_s), []).append((_c, _s))

BED_WORDS = ("BED", "BEDROOM")
TOILET_WORDS = ("TOI", "TOILET", "BATH", "BATHROOM", "WC", "POWDER")
EXTRAS = [("Study", ("STUDY", "OFFICE")), ("Servant Room", ("SERVANT", "MAID", "MAIDS", "STAFF")),
          ("Pooja Room", ("POOJA", "PUJA", "PRAYER")), ("Store Room", ("STORE",)), ("Dress Room", ("DRESS", "DRESSING"))]


def _allowed(word: str) -> int:
    return 0 if len(word) <= 2 else 1 if len(word) <= 5 else 2


@lru_cache(maxsize=200_000)
def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@lru_cache(maxsize=50_000)
def segment_letters(s: str) -> tuple[float, tuple[str, ...]]:
    """Split a run of capitals with no spaces ("MASTERBEDRM") into lexicon words, allowing small
    OCR errors per word. Returns (cost, words); unknown chunks cost their full length."""
    n = len(s)
    best: list[tuple[float, tuple[str, ...]]] = [(0.0, ())] + [(math.inf, ())] * n
    for i in range(n):
        if best[i][0] == math.inf:
            continue
        for j in range(i + 1, min(n, i + 12) + 1):
            sub = s[i:j]
            cands = []
            for L in range(len(sub) - 2, len(sub) + 3):
                for canon, sp in _BY_LEN.get(L, ()):
                    if abs(len(sp) - len(sub)) > _allowed(sp):
                        continue
                    d = lev(sub, sp)
                    if d <= _allowed(sp):
                        cands.append((d, canon))
            for d, canon in cands:
                c = best[i][0] + d + 0.01                     # tiny cost per word: prefer fewer, longer words
                if c < best[j][0]:
                    best[j] = (c, best[i][1] + (canon,))
            c = best[i][0] + len(sub) * 1.0 + 0.5             # unknown chunk
            if c < best[j][0]:
                best[j] = (c, best[i][1] + ("?" + sub,))
    return best[n]


def parse_label(text: str) -> tuple[str, float] | None:
    """OCR text -> (canonical label, cost) or None when it isn't a room label."""
    raw = text.upper().strip()
    if not raw:
        return None
    tokens = re.findall(r"[A-Z]+|\d+|[-.]", raw)
    if sum(t.isdigit() for t in tokens) > 1:            # "BED RM-2" has one number; "TOI 7 3" is a misread
        return None
    words: list[str] = []
    cost = 0.0
    letters = 0
    had_dot = "." in raw
    meaningful = 0
    for i, t in enumerate(tokens):
        if t.isalpha():
            c, ws = segment_letters(t)
            cost += c
            letters += len(t)
            for w in ws:
                if w.startswith("?"):
                    words.append(w[1:])
                else:
                    meaningful += w not in NON_ROOM_WORDS
                    words.append(w + ("." if w in ABBREV and (had_dot or ABBREV_DOTS) else ""))
        elif t.isdigit():
            if len(t) > 2:
                return None
            sep = "-" if i > 0 and tokens[i - 1] == "-" else " "
            if words:
                if sep == "-":
                    words[-1] = words[-1].rstrip(".") + "-" + t
                else:
                    words.append(t)
            else:
                words.append(t)
    if letters < 2 or not words or not meaningful:
        return None
    if cost > max(1.0, letters / 5) + 0.1:          # +0.1: the tiny per-word cost
        return None
    return " ".join(words).replace(" - ", "-"), cost


# ---------------------------------------------------------------------------------------------- dimensions
_MARKS = "'\"`´’‘”“�,.:;|"
_DIGITISH = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "J": "1", "S": "5", "B": "8",
                           "Z": "2", "G": "6"})


@dataclass(frozen=True)
class Dim:
    a: tuple[int, int]                    # (feet, inches)
    b: tuple[int, int] | None = None      # None for "5'0" WIDE"
    word: str = ""                        # WIDE | WD.

    def text(self) -> str:
        fa = f"{self.a[0]}'{self.a[1]}\""
        if self.b is None:
            return f"{fa} {self.word or 'WIDE'}"
        return f"{fa}X{self.b[0]}'{self.b[1]}\""

    def feet(self) -> tuple[float, float | None]:
        fa = self.a[0] + self.a[1] / 12
        return fa, (self.b[0] + self.b[1] / 12) if self.b else None


def _side_candidates(side: str) -> list[tuple[tuple[int, int], float]]:
    digits, marks = "", set()
    for ch in side:
        if ch.isdigit():
            digits += ch
        elif ch in _MARKS:
            marks.add(len(digits))
    if not digits or len(digits) > 4:
        return []
    out = []
    for kpos in range(1, len(digits) + 1):
        f_s, i_s = digits[:kpos], digits[kpos:]
        if kpos == len(digits):
            if len(digits) > 2:
                continue
            inch, prior = 0, (0.6 if kpos in marks else 0.25)
        else:
            if len(i_s) > 2:
                continue
            inch = int(i_s)
            prior = 1.0
            if len(i_s) == 2 and i_s[0] == "0":
                prior *= 0.3
            if kpos in marks:
                prior *= 1.3
        feet = int(f_s)
        if not (1 <= feet <= 60) or inch > 11 or (len(f_s) > 1 and f_s[0] == "0"):
            continue
        if feet > 30:
            prior *= 0.3
        if feet < 3 and len(digits) >= 3:            # "110" is 11'0", hardly ever a 1'10" room side
            prior *= 0.3
        out.append(((feet, inch), prior))
    return out


def parse_dim(text: str) -> list[tuple[Dim, float]]:
    """All valid readings of a dimension string with a prior, best first.
    "120X140" -> 12'0"X14'0"; "116'x208'" -> 11'6"X20'8"; "50WIDE" -> 5'0" WIDE."""
    s = text.upper().replace("×", "X").replace("*", "X").strip()
    if not any(ch.isdigit() for ch in s):
        return []
    word = ""
    m = re.search(r"([A-Z][A-Z. ]*)$", s)
    if m and not re.fullmatch(r"[X ]+", m.group(1)):
        tail = re.sub(r"[^A-Z]", "", m.group(1))
        cand = min(("WIDE", "WD"), key=lambda w: lev(tail, w))
        if lev(tail, cand) <= (1 if len(tail) <= 3 else 2) and len(tail) >= 2:
            word = "WD." if cand == "WD" else "WIDE"
            s = s[:m.start()].strip()
        elif re.fullmatch(r"[A-Z]{2,}", tail) and tail not in ("X",):
            letters_left = re.sub(r"[^A-Z]", "", s[:m.start()])
            if not letters_left and tail.translate(_DIGITISH).isdigit() is False:
                return []
    core = s
    # letters that are not X: allow OCR digit confusions only
    core = "".join(ch if ch == "X" or not ch.isalpha() else ch.translate(_DIGITISH) for ch in core)
    if any(ch.isalpha() and ch != "X" for ch in core):
        return []
    results: dict[Dim, float] = {}
    if word:
        side = core.replace("X", "")
        for a, p in _side_candidates(side):
            results[Dim(a, None, word)] = max(results.get(Dim(a, None, word), 0), p)
    else:
        parts = [p for p in core.split("X")]
        splits: list[tuple[str, str, float]] = []
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            splits.append((parts[0], parts[1], 1.0))
        elif len(parts) == 1:
            toks = re.findall(r"[0-9" + re.escape(_MARKS) + r"]+", core)
            toks = [t for t in toks if any(c.isdigit() for c in t)]
            if len(toks) == 2:
                splits.append((toks[0], toks[1], 0.7))
            elif len(toks) == 1 and sum(c.isdigit() for c in toks[0]) >= 4:
                t = toks[0]
                for i in range(2, len(t) - 1):
                    splits.append((t[:i], t[i:], 0.25))
        for left, right, sp in splits:
            for a, pa in _side_candidates(left):
                for b, pb in _side_candidates(right):
                    d = Dim(a, b)
                    results[d] = max(results.get(d, 0.0), pa * pb * sp)
    if not results:
        return []
    top = max(results.values())
    return sorted(((d, p / top) for d, p in results.items()), key=lambda x: -x[1])


def split_mixed(text: str) -> tuple[str, str] | None:
    """'UTILITY 3'7" WIDE' -> ('UTILITY', '3'7" WIDE');  '37WDBAL' (3'7" WD. BAL.) -> ('BAL', '37WD')"""
    pre = re.match(r"^\s*([0-9'\"`´’”�.\s]{2,8}\s*(?:WD|WIDE|WDE)\.?)\s*([A-Z].*)$", text.upper())
    if pre and parse_dim(pre.group(1)) and parse_label(pre.group(2)):
        return pre.group(2).strip(), pre.group(1).strip()
    m = re.search(r"\d", text)
    if not m or m.start() < 3:
        return None
    left, right = text[:m.start()].strip(), text[m.start():].strip()
    if parse_label(left) and parse_dim(right):
        return left, right
    return None


def count_rooms(labels: list[str]) -> tuple[int, int, list[str]]:
    beds = toilets = 0
    extras: list[str] = []
    for lab in labels:
        words = set(re.findall(r"[A-Z]+", (lab or "").upper()))
        if words & set(BED_WORDS) and not (words & {"GUEST"} and False):
            beds += 1
        elif words & set(TOILET_WORDS):
            toilets += 1
        for name, keys in EXTRAS:
            if words & set(keys) and name not in extras:
                extras.append(name)
    return beds, toilets, extras


# ---------------------------------------------------------------------------------------------- OCR
_ocr_lock = threading.Lock()


def _engine():
    from registry_ocr import _get_engine
    return _get_engine()


def _shared_lock():
    try:
        from ..qa import _ocr_lock as qa_lock        # one OCR session for the whole process
        return qa_lock
    except Exception:  # noqa: BLE001
        return _ocr_lock


def ocr_full(img: np.ndarray) -> list[tuple[list[float], str, float]]:
    with _shared_lock():
        res, _ = _engine()(img)
    out = []
    for box, t, c in res or []:
        b = np.array(box, dtype=np.float32)
        out.append(([float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 0].max()), float(b[:, 1].max())],
                    str(t), float(c)))
    return out


def ocr_rec(img: np.ndarray) -> tuple[str, float]:
    with _shared_lock():
        res, _ = _engine()(img, use_det=False, use_cls=False, use_rec=True)
    if not res:
        return "", 0.0
    t, c = res[0][0], res[0][1]
    return str(t), float(c)


@dataclass
class Reading:
    box: list[float]              # ORIGINAL pixels
    text: str
    conf: float
    variant: str


@dataclass
class Group:
    box: list[float]
    readings: list[Reading] = field(default_factory=list)
    kind: str = "noise"           # label | dim | noise | junk
    label: str | None = None
    label_conf: float = 0.0
    dim_cands: list[tuple[Dim, float]] = field(default_factory=list)
    vertical: bool = False
    support: int = 0
    rotation: str = "ccw"

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self):
        return (self.box[1] + self.box[3]) / 2

    @property
    def w(self):
        return self.box[2] - self.box[0]

    @property
    def h(self):
        return self.box[3] - self.box[1]


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def _merge_lines(reads: list[Reading], walls1x: np.ndarray | None) -> list[Reading]:
    """Join boxes of one line ("80" "56" -> "80 56") unless a wall lies between them."""
    reads = sorted(reads, key=lambda r: (r.box[1], r.box[0]))
    used = [False] * len(reads)
    out = []
    for i, r in enumerate(reads):
        if used[i]:
            continue
        cur = Reading(list(r.box), r.text, r.conf, r.variant)
        changed = True
        while changed:
            changed = False
            for j, q in enumerate(reads):
                if used[j] or j == i or q is r:
                    continue
                h = min(cur.box[3] - cur.box[1], q.box[3] - q.box[1])
                yov = min(cur.box[3], q.box[3]) - max(cur.box[1], q.box[1])
                if yov < 0.6 * h:
                    continue
                left, right = (cur, q) if cur.box[0] <= q.box[0] else (q, cur)
                gap = right.box[0] - left.box[2]
                if gap > 0.9 * h or gap < -0.5 * h:
                    continue
                if walls1x is not None and gap > 0:
                    y0, y1 = int(max(cur.box[1], q.box[1])), int(min(cur.box[3], q.box[3])) + 1
                    x0, x1 = int(left.box[2]), int(right.box[0]) + 1
                    if walls1x[y0:y1, x0:x1].any():
                        continue
                cur = Reading([min(cur.box[0], q.box[0]), min(cur.box[1], q.box[1]),
                               max(cur.box[2], q.box[2]), max(cur.box[3], q.box[3])],
                              f"{left.text} {right.text}", (cur.conf + q.conf) / 2, cur.variant)
                used[j] = True
                changed = True
        used[i] = True
        out.append(cur)
    return out


def read_all(img: np.ndarray, walls1x: np.ndarray | None, prof: dict) -> list[Reading]:
    reads: list[Reading] = []
    for s in prof["text"]["ocr_scales"]:
        var = ocr_variant(img, s)
        rs = [Reading([v / s for v in b], t, c, f"x{s:g}") for b, t, c in ocr_full(var) if t.strip()]
        reads += _merge_lines(rs, walls1x)
    return reads


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def group_readings(reads: list[Reading]) -> list[Group]:
    """Readings of the same text from different variants. IoU, not containment: a big faint watermark
    box must not swallow the room label it happens to cover."""
    groups: list[Group] = []
    for r in sorted(reads, key=lambda r: -r.conf):
        g = next((g for g in groups if _iou(g.box, r.box) >= 0.35), None)
        if g is None:
            groups.append(Group(box=list(r.box), readings=[r]))
        else:
            g.readings.append(r)
            bs = np.array([q.box for q in g.readings])
            g.box = np.median(bs, axis=0).tolist()
    return groups


def _crop(img: np.ndarray, box, pad: float = 2.0, k: float = 4.0) -> np.ndarray | None:
    H, W = img.shape[:2]
    x0, y0 = max(0, int(box[0] - pad)), max(0, int(box[1] - pad))
    x1, y1 = min(W, int(math.ceil(box[2] + pad))), min(H, int(math.ceil(box[3] + pad)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return ocr_variant(img[y0:y1, x0:x1], k)


def _columns(img: np.ndarray, box) -> list[list[float]]:
    """Ink columns inside a tall box (a vertical label and its dimension often come as one box)."""
    H, W = img.shape[:2]
    x0, y0 = max(0, int(box[0]) - 1), max(0, int(box[1]) - 1)
    x1, y1 = min(W, int(math.ceil(box[2])) + 1), min(H, int(math.ceil(box[3])) + 1)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return []
    ink = (gray < 150).astype(np.uint8)
    prof = ink.sum(axis=0) > max(1, 0.03 * ink.shape[0])
    cols, start = [], None
    for x, on in enumerate(list(prof) + [False]):
        if on and start is None:
            start = x
        elif not on and start is not None:
            cols.append([start, x])
            start = None
    merged: list[list[int]] = []
    for c in cols:                                     # bridge 1 px gaps inside a glyph column
        if merged and c[0] - merged[-1][1] <= 1:
            merged[-1][1] = c[1]
        else:
            merged.append(c)
    out = []
    for a, b in merged:
        if b - a >= 3:
            sub = ink[:, a:b]
            rows = np.flatnonzero(sub.any(axis=1))
            out.append([float(x0 + a), float(y0 + rows.min()), float(x0 + b), float(y0 + rows.max() + 1)])
    return out


def add_rotated_readings(img: np.ndarray, groups: list[Group]):
    """Vertical text: split the box into ink columns (label and dimension are separate lines), read each
    column rotated both ways and keep the direction that parses: "cw" text reads top->bottom (it becomes
    upright when turned counter-clockwise), "ccw" text reads bottom->top."""
    out: list[Group] = []
    for g in groups:
        if not (g.h > 1.8 * g.w and g.h > 15):
            out.append(g)
            continue
        cols = _columns(img, g.box)
        parts = [g] if len(cols) < 2 else [Group(box=c) for c in cols]
        for part in parts:
            part.vertical = True
            crop = _crop(img, part.box)
            if crop is None:
                out.append(part)
                continue
            scores = {}
            for rot, name in ((cv2.ROTATE_90_COUNTERCLOCKWISE, "cw"), (cv2.ROTATE_90_CLOCKWISE, "ccw")):
                t, c = ocr_rec(cv2.rotate(crop, rot))
                if t.strip():
                    part.readings.append(Reading(list(part.box), t, c, f"rot-{name}"))
                    scores[name] = c * (1.0 if (parse_label(t) or parse_dim(t)) else 0.4)
            if scores:
                part.rotation = max(scores, key=scores.get)
                if len(parts) > 1:                     # keep only the readings in the winning direction
                    part.readings = [r for r in part.readings if r.variant == f"rot-{part.rotation}"]
            out.append(part)
    groups[:] = out


def binarise(crop: np.ndarray) -> np.ndarray:
    """Sauvola adaptive threshold: text on tiles / hatching becomes clean black on white."""
    from skimage.filters import threshold_sauvola

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    win = max(15, (min(gray.shape) // 2) | 1)
    t = threshold_sauvola(gray, window_size=win, k=0.2)
    out = np.where(gray > t, 255, 0).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def add_crop_readings(img: np.ndarray, groups: list[Group], binarised: bool = False):
    """Re-read every group from a tight x4 sharpened crop (recognition only); optionally also a x5
    Sauvola-binarised crop ([text] binarised_vote - on the Prestige set it lowered agreement)."""
    for g in groups:
        if g.vertical:
            continue
        crop = _crop(img, g.box, pad=1.5, k=4.0)
        if crop is not None:
            t, c = ocr_rec(crop)
            if t.strip():
                g.readings.append(Reading(list(g.box), t, c, "crop4"))
        crop5 = _crop(img, g.box, pad=1.5, k=5.0) if binarised else None
        if crop5 is not None:
            t, c = ocr_rec(binarise(crop5))
            if t.strip():
                g.readings.append(Reading(list(g.box), t, c, "sauvola5"))


def recover_missing(img: np.ndarray, text_ink: np.ndarray, k: float, groups: list[Group], prof: dict,
                    limit: int = 40) -> list[Group]:
    """Text the detector missed: ink components of text size, merged into lines, read one by one."""
    t = prof["text"]
    n, lbl, st, _ = cv2.connectedComponentsWithStats(text_ink, connectivity=8)
    m = np.zeros_like(text_ink)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if t["min_line_px"] * k * 0.5 <= h <= t["max_line_px"] * k and w <= 12 * k and a >= 2 * k:
            m[lbl == i] = 1
    lines = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (int(3 * k), int(1 * k) | 1)))
    n2, _, st2, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    found: list[Group] = []
    cand = []
    for i in range(1, n2):
        x, y, w, h, a = st2[i]
        box = [x / k, y / k, (x + w) / k, (y + h) / k]
        bw, bh = box[2] - box[0], box[3] - box[1]
        if not (t["min_line_px"] <= bh <= t["max_line_px"]) or bw < 1.5 * bh or bw > 30 * bh:
            continue
        if any(_overlap(box, [g.box[0] - 2, g.box[1] - 2, g.box[2] + 2, g.box[3] + 2]) > 0.2 for g in groups):
            continue
        cand.append(box)
    for box in cand[:limit]:
        crop = _crop(img, box, pad=1.5, k=4.0)
        if crop is None:
            continue
        txt, c = ocr_rec(crop)
        if c < 0.75 or not txt.strip():
            continue
        lab = parse_label(txt)
        dims = parse_dim(txt)
        if (lab and lab[1] <= 1 and len(re.sub(r"[^A-Z]", "", txt.upper())) >= 3) or (dims and dims[0][1] >= 0.8):
            found.append(Group(box=box, readings=[Reading(box, txt, c, "recover")]))
    return found


# ---------------------------------------------------------------------------------------------- votes
def classify(groups: list[Group], plan_bbox, prof: dict, brands: list[str]) -> list[Group]:
    """Decide what every group is and vote on its text. Mixed lines are split into two groups."""
    junk_kw = [k.upper() for k in prof["junk"]["caption_keywords"]]
    strong_kw = ["TYPE", "LEVEL", "FLOOR", "SALEABLE", "SQFT", "SQ.FT", "SUPER", "CARPET", "TOWER", "WING"]
    brand_kw = [b.upper() for b in (prof["junk"]["brand_words"] + list(brands or []))]
    out: list[Group] = []
    for g in groups:
        texts = " ".join(r.text.upper() for r in g.readings)
        alnum = re.sub(r"[^A-Z0-9]", "", texts)
        if any(re.sub(r"[^A-Z0-9]", "", b) and re.sub(r"[^A-Z0-9]", "", b) in alnum for b in brand_kw):
            g.kind = "junk"
            out.append(g)
            continue
        inside = plan_bbox is None or (plan_bbox[0] <= g.cx <= plan_bbox[2] and plan_bbox[1] <= g.cy <= plan_bbox[3])
        if not inside or any(k in texts for k in strong_kw):
            g.kind = "junk" if (not inside or any(k in texts for k in junk_kw)) else g.kind
            if g.kind == "junk":
                out.append(g)
                continue
        # split readings that hold "LABEL dimension" into two groups
        mixed = [split_mixed(r.text) for r in g.readings]
        if sum(1 for m in mixed if m) >= max(1, len(g.readings) / 2):
            lab_g = Group(box=list(g.box), vertical=g.vertical, rotation=g.rotation)
            dim_g = Group(box=list(g.box), vertical=g.vertical, rotation=g.rotation)
            for r, m in zip(g.readings, mixed):
                if m:
                    lab_g.readings.append(Reading(r.box, m[0], r.conf, r.variant))
                    dim_g.readings.append(Reading(r.box, m[1], r.conf, r.variant))
            _vote(lab_g)
            _vote(dim_g)
            out += [lab_g, dim_g]
            continue
        _vote(g)
        out.append(g)
    return out


def _vote(g: Group):
    lab_votes: dict[str, float] = {}
    spellings: dict[str, list[str]] = {}
    dim_votes: dict[Dim, float] = {}
    lab_w = dim_w = 0.0
    for r in g.readings:
        lab = parse_label(r.text)
        dims = parse_dim(r.text)
        digits = sum(ch.isdigit() for ch in r.text)
        letters = sum(ch.isalpha() for ch in r.text)
        if dims and digits >= max(2, letters - 4):
            for d, p in dims:
                dim_votes[d] = dim_votes.get(d, 0.0) + r.conf * p
            dim_w += r.conf
        elif lab:
            pen = max(0.5, 1 - 0.15 * lab[1])
            key = lab[0].replace(" ", "")                 # "BEDROOM-2" and "BED ROOM-2" are one vote
            lab_votes[key] = lab_votes.get(key, 0.0) + r.conf * pen
            spellings.setdefault(key, []).append(lab[0])
            lab_w += r.conf
    # confidence = (share of the valid readings that agree) x (their mean OCR confidence). Empty or
    # garbage readings don't count against it - they carry no information about the text.
    if lab_w >= dim_w and lab_votes:
        best = max(lab_votes, key=lab_votes.get)
        # show the spelling with the most word breaks (OCR drops spaces, it never invents them)
        g.kind, g.label = "label", max(spellings[best], key=lambda s: (s.count(" "), spellings[best].count(s)))
        agree = [r for r in g.readings if (parse_label(r.text) or ("",))[0].replace(" ", "") == best]
        g.support = len(agree)
        quality = sum(r.conf for r in agree) / max(1, len(agree))
        g.label_conf = (lab_votes[best] / lab_w) * quality
    elif dim_votes:
        g.kind = "dim"
        quality = dim_w / max(1, sum(1 for r in g.readings if parse_dim(r.text)))
        g.dim_cands = sorted(((d, (v / dim_w) * quality) for d, v in dim_votes.items()), key=lambda x: -x[1])
    else:
        g.kind = "noise"


def pair(groups: list[Group]) -> list[tuple[Group | None, Group | None]]:
    """Label + the dimension line right below it (or beside it for vertical text)."""
    labels = [g for g in groups if g.kind == "label"]
    dims = [g for g in groups if g.kind == "dim"]
    taken: set[int] = set()
    pairs: list[tuple[Group | None, Group | None]] = []
    for lab in labels:
        best, best_d = None, None
        for i, d in enumerate(dims):
            if i in taken:
                continue
            if lab.vertical or d.vertical:
                dx = d.box[0] - lab.box[2] if d.cx > lab.cx else lab.box[0] - d.box[2]
                aligned = abs(d.cy - lab.cy) <= 0.6 * max(lab.h, d.h)
                ok = aligned and -0.5 * lab.w <= dx <= 1.6 * max(lab.w, d.w)
                dist = abs(dx)
            else:
                dy = d.box[1] - lab.box[3]
                aligned = abs(d.cx - lab.cx) <= 0.6 * max(lab.w, d.w)
                ok = aligned and -0.5 * lab.h <= dy <= 1.6 * lab.h
                dist = abs(dy)
            if ok and (best_d is None or dist < best_d):
                best, best_d = i, dist
        if best is not None:
            taken.add(best)
            pairs.append((lab, dims[best]))
        else:
            pairs.append((lab, None))
    for i, d in enumerate(dims):
        if i not in taken:
            pairs.append((None, d))
    return pairs
