"""
Cut builder symbol templates (WC, basin, hob, sink, chair, dining set ...) from one floor plan, for the
OpenCV engine's template matcher (homish_enrich/cv/templates.py).

    python tools/harvest_templates.py --profile prestige --plan <original.jpg> --ppf 11.709 ^
        --box wc:379,334,395,360:bottom:toilet ^
        --box hob:180,480,201,500:bottom:kitchen

Each --box is  icon:x0,y0,x1,y1:back:room[,room...][:threshold][:mirror]
  icon   library icon to draw for a hit (homish_enrich/cv/icons.py)
  box    the symbol in ORIGINAL pixels of --plan (tight, a pixel or two of margin)
  back   the side of the symbol that stands against the wall (top / bottom / left / right)
  rooms  room types to search in (toilet, kitchen, dining, living, bedroom, utility ...)
--ppf is that plan's scale in pixels per foot (scene.json "px_per_ft" of a redraw of it).

Files go to assets/cv_profiles/templates/<profile>/ with templates.json; existing entries with the same
name are replaced. Check a new template on a few plans (--debug overlays) before relying on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from homish_enrich.cv.icons import ICONS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ppf", type=float, required=True)
    ap.add_argument("--box", action="append", required=True)
    ap.add_argument("--name-suffix", default="")
    args = ap.parse_args()
    img = cv2.imread(args.plan, cv2.IMREAD_GRAYSCALE)
    if img is None:
        ap.error(f"cannot read {args.plan}")
    out = ROOT / "assets" / "cv_profiles" / "templates" / args.profile
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "templates.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    for spec in args.box:
        parts = spec.split(":")
        icon, box, back, rooms = parts[0], parts[1], parts[2], parts[3]
        threshold = float(parts[4]) if len(parts) > 4 and parts[4] else 0.55
        mirror = len(parts) > 5 and parts[5] == "mirror"
        if icon.split("#")[0] not in ICONS:
            ap.error(f"unknown icon {icon}")
        x0, y0, x1, y1 = (int(v) for v in box.split(","))
        name = icon.replace("#", "_") + args.name_suffix
        cv2.imwrite(str(out / f"{name}.png"), img[y0:y1, x0:x1])
        meta = [m for m in meta if m["file"] != f"{name}.png"]
        meta.append({"file": f"{name}.png", "icon": icon.split("#")[0], "back": back, "ppf": args.ppf,
                     "rooms": rooms.split(","), "threshold": threshold, "mirror": mirror,
                     "source": {"plan": Path(args.plan).name, "box": [x0, y0, x1, y1]}})
        print(f"  {name}: {x1 - x0}x{y1 - y0} px, back={back}, rooms={rooms}")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
