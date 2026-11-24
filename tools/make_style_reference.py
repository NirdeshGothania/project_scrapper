"""
Build the floor-plan STYLE REFERENCE pair used by every redraw (assets/floorplan_style/).

The image model is shown one worked example - a 99acres original and the Homish redraw we liked -
and asked to redraw the new plan the same way. That is what keeps every plan looking like the
approved one, whichever image model is used.

  # from a published Homish image (strip is cut off, the faint centre logo is removed exactly):
  python tools/make_style_reference.py --published output/<slug>/floorplans_homish/<file>.png ^
         --original-url https://newprojects.99acres.com/.../rh3vwi6k.jpg

  # from a raw model output (floorplans_homish/raw/<file>.png, saved for every new image):
  python tools/make_style_reference.py --raw output/<slug>/floorplans_homish/raw/<file>.png ^
         --original path/to/original.jpg

After changing the reference, bump [floorplans] prompt_version so plans are regenerated in the new style.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from homish_enrich.config import load_config  # noqa: E402
from homish_enrich.watermark import _scaled_logo, strip_height  # noqa: E402


def unwatermark(published: bytes, n_lines: int, cfg) -> Image.Image:
    """Invert compose(): cut the info strip and undo the centre logo's alpha blend."""
    img = Image.open(io.BytesIO(published)).convert("RGB")
    W, total_h = img.size
    H = total_h - strip_height(W, n_lines, cfg) if cfg.floorplans["info_strip"] else total_h
    plan = np.asarray(img.crop((0, 0, W, H)), dtype=np.float64)
    wm = cfg.watermark
    if wm["center_opacity"] > 0:
        logo = Image.open(cfg.path(wm["logo_path"])).convert("RGBA")
        c = _scaled_logo(logo, round(W * wm["center_width_pct"]), wm["center_opacity"])
        x0, y0 = (W - c.width) // 2, (H - c.height) // 2
        arr = np.asarray(c, dtype=np.float64)
        a = arr[..., 3:4] / 255.0
        region = plan[y0:y0 + c.height, x0:x0 + c.width]
        plan[y0:y0 + c.height, x0:x0 + c.width] = (region - arr[..., :3] * a) / np.maximum(1e-6, 1 - a)
    return Image.fromarray(np.clip(np.rint(plan), 0, 255).astype(np.uint8))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--published", help="published Homish PNG (with strip + watermark)")
    src.add_argument("--raw", help="raw model output PNG (no strip, no watermark)")
    org = ap.add_mutually_exclusive_group(required=True)
    org.add_argument("--original", help="the 99acres original image file")
    org.add_argument("--original-url", help="the 99acres original image URL")
    ap.add_argument("--strip-lines", type=int, default=3, help="lines in the info strip of --published (default 3)")
    ap.add_argument("--config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg.path(cfg.floorplans["style_reference_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.published:
        redraw = unwatermark(Path(args.published).read_bytes(), args.strip_lines, cfg)
    else:
        redraw = Image.open(args.raw).convert("RGB")
    if args.original_url:
        from homish_enrich.floorplans import download
        original = download(args.original_url)
    else:
        original = Path(args.original).read_bytes()
    Image.open(io.BytesIO(original)).convert("RGB").save(out_dir / "original.png", "PNG")
    redraw.save(out_dir / "homish.png", "PNG")
    print(f"wrote {out_dir / 'original.png'} and {out_dir / 'homish.png'} ({redraw.width}x{redraw.height})")
    print("Now bump [floorplans] prompt_version in enrich.config.toml if this replaces an older reference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
