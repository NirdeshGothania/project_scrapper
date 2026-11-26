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


@lru_cache(maxsize=4)
def _logo_data_uri(path: str) -> tuple[str, int, int]:
    import base64

    raw = Path(path).read_bytes()
    im = Image.open(io.BytesIO(raw))
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii"), im.width, im.height


def compose_svg(plan_svg: str, lines: list[str], cfg: Config) -> str:
    """SVG twin of compose(): the vector plan + the same info strip, corner logo and faint centre mark
    (same sizes, positions and opacities), so the SVG looks exactly like the published PNG."""
    import re
    from xml.sax.saxutils import escape

    fp, wm = cfg.floorplans, cfg.watermark
    m = re.search(r'<svg[^>]*\bwidth="([\d.]+)"[^>]*\bheight="([\d.]+)"[^>]*>', plan_svg)
    if not m:
        raise ValueError("plan SVG has no width/height")
    w0, h0 = float(m.group(1)), float(m.group(2))
    inner = plan_svg[m.end():plan_svg.rfind("</svg>")]
    long0 = max(w0, h0)
    s = 1.0
    if long0 > fp["max_long_edge"]:
        s = fp["max_long_edge"] / long0
    elif long0 < (fp.get("min_long_edge") or 0):
        s = fp["min_long_edge"] / long0
    W, H = round(w0 * s), round(h0 * s)
    uri, lw, lh = _logo_data_uri(str(cfg.path(wm["logo_path"])))
    use_strip = fp["info_strip"] and lines
    margin, sizes, line_h, strip_h = _strip_metrics(W, len(lines) if lines else 1, cfg)
    total_h = H + (strip_h if use_strip else 0)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" '
         f'height="{total_h}" viewBox="0 0 {W} {total_h}">',
         f'<rect width="{W}" height="{total_h}" fill="#FFFFFF"/>',
         f'<g id="plan" transform="scale({s:.6f})">{inner}</g>']
    if wm["center_opacity"] > 0:
        cw = round(W * wm["center_width_pct"])
        ch = round(lh * cw / lw)
        o.append(f'<image id="watermark" x="{(W - cw) // 2}" y="{(H - ch) // 2}" width="{cw}" height="{ch}" '
                 f'opacity="{wm["center_opacity"]}" href="{uri}" xlink:href="{uri}"/>')
    corner_w = round(W * wm["corner_width_pct"])
    corner_h = round(lh * corner_w / lw)
    if not use_strip:
        o.append(f'<image x="{W - corner_w - margin}" y="{H - corner_h - margin}" width="{corner_w}" '
                 f'height="{corner_h}" opacity="{wm["corner_opacity"]}" href="{uri}" xlink:href="{uri}"/>')
    else:
        max_h = round(strip_h * 0.6)
        if corner_h > max_h:
            corner_h = max_h
            corner_w = round(lw * corner_h / lh)
        o.append(f'<line x1="0" y1="{H}" x2="{W}" y2="{H}" stroke="#E5E7EB" stroke-width="{max(1, round(W / 600))}"/>')
        o.append(f'<image x="{W - corner_w - margin}" y="{H + (strip_h - corner_h) // 2}" width="{corner_w}" '
                 f'height="{corner_h}" opacity="{wm["corner_opacity"]}" href="{uri}" xlink:href="{uri}"/>')
        probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        text_max_w = W - corner_w - 3 * margin
        y = H + margin
        for i, (text, size, lh_) in enumerate(zip(lines, sizes, line_h)):
            bold = i == 0
            font = _fit_font(probe, text, fp["info_strip_font"] if bold else fp["info_strip_font_regular"],
                             bold, size, text_max_w)
            colour = "#%02X%02X%02X" % (GREEN if bold else CHARCOAL)
            o.append(f'<text x="{margin}" y="{y}" font-family="Inter, \'Segoe UI\', Arial, sans-serif" '
                     f'font-size="{getattr(font, "size", size)}" font-weight="{600 if bold else 400}" fill="{colour}" '
                     f'dominant-baseline="text-before-edge">{escape(text)}</text>')
            y += lh_
    o.append("</svg>")
    return "\n".join(o)
