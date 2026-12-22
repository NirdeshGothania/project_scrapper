"""
Build the 3D floor plan from scene.json files (the 2D engine's editable vector model), no detection:

    python tools/render_3d.py output/<project>/review/<key>/scene.json [more ...] [--out DIR]
    python tools/render_3d.py "output/*/review/*/scene.json" --views axo top --no-glb

Writes per scene: <name>_<view>.png, <name>.glb and <name>_viewer.html (open it in a browser: orbit /
zoom the model). Default output folder: next to each scene.json, in 3d/.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from homish_enrich.config import load_config  # noqa: E402
from homish_enrich.cv.scene import Scene  # noqa: E402
from homish_enrich.cv3d import build_3d  # noqa: E402
from homish_enrich.cv3d.viewer import viewer_html  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="+", help="scene.json files or globs")
    ap.add_argument("--out", help="output folder (default: <scene folder>/3d)")
    ap.add_argument("--views", nargs="*", help="views to render (default: [floorplans_3d] views)")
    ap.add_argument("--no-glb", action="store_true")
    ap.add_argument("--config", help="path to enrich.config.toml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.no_glb:
        cfg.setdefault("floorplans_3d", {})["glb"] = False
    paths = [Path(p) for a in args.scenes for p in (sorted(glob.glob(a)) or [a])]
    rc = 0
    for p in paths:
        scene = Scene.from_json(p.read_text(encoding="utf-8"))
        res = build_3d(scene, cfg, views=args.views)
        out = Path(args.out) if args.out else p.parent / "3d"
        out.mkdir(parents=True, exist_ok=True)
        stem = p.parent.name if p.name == "scene.json" else p.stem
        for v, png in res.views.items():
            (out / f"{stem}_{v}.png").write_bytes(png)
        if res.glb:
            (out / f"{stem}.glb").write_bytes(res.glb)
            first = next(iter(res.views.values()), None)
            (out / f"{stem}_viewer.html").write_text(viewer_html(res.glb, f"3D floor plan - {stem}", first),
                                                    encoding="utf-8")
        status = "ok" if res.qa["pass"] else "CHECK " + ", ".join(res.qa["reasons"])
        print(f"{stem}: {status}  {res.seconds}s  tris={res.model.triangles}  "
              f"views={ {k: v['seconds'] for k, v in res.info['views'].items()} }  -> {out}")
        print("   ", json.dumps(res.model.stats, default=str))
        rc |= 0 if res.qa["pass"] else 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
