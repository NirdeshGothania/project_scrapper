"""
Pillow compositing (plan §4.5): info strip with unit details + Homish logo watermark.

Pure function: bytes in -> PNG bytes out. Done in code (never by the AI) so the text and the
mark are exact and identical on every image.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import Config

GREEN = (18, 185, 129)        # #12B981 Homish green
CHARCOAL = (43, 43, 43)       # #2B2B2B
DIVIDER = (229, 231, 235)     # #E5E7EB

_FALLBACK_BOLD = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/Library/Fonts/Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
_FALLBACK_REGULAR = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf", "DejaVuSans.ttf"]


@lru_cache(maxsize=64)
def _font(preferred: str, bold: bool, size: int) -> ImageFont.ImageFont:
    for cand in [preferred, *(_FALLBACK_BOLD if bold else _FALLBACK_REGULAR)]:
        try:
            if cand and (Path(cand).exists() or "/" not in cand):
                return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default()


@lru_cache(maxsize=4)
def _logo(path: str) -> Image.Image:
    return Image.open(path).convert("RGBA")


def _scaled_logo(logo: Image.Image, width: int, opacity: float, max_height: int | None = None) -> Image.Image:
    w = max(1, width)
    h = max(1, round(logo.height * w / logo.width))
    if max_height and h > max_height:
        h = max(1, max_height)
        w = max(1, round(logo.width * h / logo.height))
    out = logo.resize((w, h), Image.LANCZOS)
    alpha = out.getchannel("A").point(lambda a: round(a * opacity))
    out.putalpha(alpha)
    return out


def _text_w(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    l, _, r, _ = draw.textbbox((0, 0), text, font=font)
    return r - l


def _fit_font(draw, text: str, preferred: str, bold: bool, size: int, max_w: int):
    while size > 9:
        f = _font(preferred, bold, size)
        if _text_w(draw, text, f) <= max_w:
            return f
        size -= 1
    return _font(preferred, bold, size)


def _strip_metrics(W: int, n_lines: int, cfg: Config) -> tuple[int, list[int], list[int], int]:
    margin = max(8, round(W * cfg.watermark["margin_pct"]))
    sizes = [max(12, round(W * 0.026))] + [max(10, round(W * 0.020))] * (n_lines - 1)
    line_h = [round(s * 1.45) for s in sizes]
    return margin, sizes, line_h, sum(line_h) + 2 * margin


def strip_height(W: int, n_lines: int, cfg: Config) -> int:
    """Height of the info strip compose() adds under a plan W pixels wide."""
    return _strip_metrics(W, n_lines, cfg)[3]


def compose(image_bytes: bytes, lines: list[str], cfg: Config) -> tuple[bytes, int, int]:
    """Return (png_bytes, width, height) with optional info strip + corner/centre logo."""
    fp, wm = cfg.floorplans, cfg.watermark
    plan = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    long_edge = fp["max_long_edge"]
    if max(plan.size) > long_edge:
        plan.thumbnail((long_edge, long_edge), Image.LANCZOS)
    min_edge = fp.get("min_long_edge") or 0
    if max(plan.size) < min_edge:                     # small model outputs: keep the strip text crisp
        f = min_edge / max(plan.size)
        plan = plan.resize((round(plan.width * f), round(plan.height * f)), Image.LANCZOS)
    W, H = plan.size
    margin = max(8, round(W * wm["margin_pct"]))
    logo = _logo(str(cfg.path(wm["logo_path"])))

    # faint centre mark on the plan itself (hard to crop out)
    plan = plan.convert("RGBA")
    if wm["center_opacity"] > 0:
        c = _scaled_logo(logo, round(W * wm["center_width_pct"]), wm["center_opacity"])
        plan.alpha_composite(c, ((W - c.width) // 2, (H - c.height) // 2))

    use_strip = fp["info_strip"] and lines
    if not use_strip:
        corner = _scaled_logo(logo, round(W * wm["corner_width_pct"]), wm["corner_opacity"])
        plan.alpha_composite(corner, (W - corner.width - margin, H - corner.height - margin))
        canvas = plan
    else:
        _, sizes, line_h, strip_h = _strip_metrics(W, len(lines), cfg)
        canvas = Image.new("RGBA", (W, H + strip_h), (255, 255, 255, 255))
        canvas.alpha_composite(plan, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.line([(0, H), (W, H)], fill=DIVIDER, width=max(1, round(W / 600)))

        corner = _scaled_logo(logo, round(W * wm["corner_width_pct"]), wm["corner_opacity"],
                              max_height=round(strip_h * 0.6))
        canvas.alpha_composite(corner, (W - corner.width - margin, H + (strip_h - corner.height) // 2))

        text_max_w = W - corner.width - 3 * margin
        y = H + margin
        for i, (text, size, lh) in enumerate(zip(lines, sizes, line_h)):
            bold = i == 0
            font = _fit_font(draw, text, fp["info_strip_font"] if bold else fp["info_strip_font_regular"],
                             bold, size, text_max_w)
            draw.text((margin, y), text, font=font, fill=GREEN if bold else CHARCOAL)
            y += lh

    out = io.BytesIO()
    canvas.convert("RGB").save(out, format="PNG", optimize=False)
    return out.getvalue(), canvas.width, canvas.height
