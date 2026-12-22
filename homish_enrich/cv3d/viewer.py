"""
Self-contained HTML preview of a GLB (review only, never bundled): Google's <model-viewer> web component
from a pinned CDN build, with the model embedded as a data URI so the file also works from file://.
Orbit, zoom and pan with the mouse; this is the same component a Homish project page can use.
"""

from __future__ import annotations

import base64
import html

MODEL_VIEWER = "https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"


def viewer_html(glb: bytes, title: str = "3D floor plan", poster_png: bytes | None = None) -> str:
    src = "data:model/gltf-binary;base64," + base64.b64encode(glb).decode("ascii")
    poster = ""
    if poster_png:
        poster = ' poster="data:image/png;base64,' + base64.b64encode(poster_png).decode("ascii") + '"'
    t = html.escape(title)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{t}</title>
<script type="module" src="{MODEL_VIEWER}"></script>
<style>
  :root {{ --bg: #f6f6f4; --fg: #2b2b2b; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg: #1d1f21; --fg: #e8e8e6; }} }}
  html, body {{ margin: 0; height: 100%; background: var(--bg); color: var(--fg);
               font: 14px Inter, "Segoe UI", Arial, sans-serif; }}
  header {{ padding: 12px 16px; font-weight: 600; }}
  model-viewer {{ width: 100%; height: calc(100% - 48px); background: var(--bg); }}
</style></head>
<body><header>{t}</header>
<model-viewer src="{src}"{poster} camera-controls touch-action="pan-y" shadow-intensity="1" exposure="1.05"
  camera-orbit="-30deg 40deg auto" environment-image="neutral" interaction-prompt="none"></model-viewer>
</body></html>
"""
