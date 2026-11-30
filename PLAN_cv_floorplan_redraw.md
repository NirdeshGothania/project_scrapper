# Floor-Plan Redraw without Generative AI: OpenCV Plan

**Scope:** replace the image-model redraw in the floor-plan stage (`VertexClient.edit_image` + the Gemini
vision review + the Gemini plan spec) with a **deterministic computer-vision pipeline**: read the 99acres
original with classical image processing + OCR, rebuild it as a **vector scene** (walls, windows, doors,
rooms, text, fixtures), then **render** that scene in the Homish house style.

Everything around the redraw stays as it is: download + source cache, `plan_context`, info strip + watermark
(`watermark.compose`), GCS upload, manifest, `project.homish.json`.

**Status:** ✅ implemented (phases C1–C8, see §12): `homish_enrich/cv/`, `[floorplans] engine = "cv"` (default).
Tests: `python -m unittest tests.test_cv tests.test_enrich -v` (57 offline tests).

---

## 0. Why

| Problem with the image model (seen in `output/.../review/`) | What CV changes |
|---|---|
| Changes text: `TOI. 5'0"X3'3"` came back as `TOL 5'6"X3'3"` | Text is **typeset by code** from OCR. It can be unread (→ review) but never silently rewritten. |
| "Layout differs from the original", lost dimensions (67 % recall) | Geometry is **measured** from the original's pixels. The output sits in the same coordinate frame, so fidelity can be checked pixel by pixel. |
| Needs a paid billing account; Free Trial refused (§13.1 of the Vertex plan) | No API calls. Runs offline at about 1–3 s per plan on a CPU. |
| Non-deterministic: retries, `max_attempts`, a QA model to judge the redraw | Same input → same output. QA becomes arithmetic. |
| Raster only (decision D5 wanted an SVG) | The scene is vector, so **SVG comes free** alongside the PNG. |

What it costs: per-builder tuning. CV works because a builder draws every plan the same way. The answer to
that is a **builder profile** (§5) with auto-calibration, plus the review queue for anything that doesn't fit.

---

## 1. What the inputs look like (measured on the 16 Prestige Shantiniketan sources)

- JPEG, **706–822 px wide × 502–568 px high**, RGB, visible JPEG blocking. Room text is about **7–9 px cap height**.
- **Walls:** solid near-black, thick (outer ≈ 5–7 px, inner ≈ 3–5 px), almost all axis-aligned (Manhattan).
- **Windows:** saturated **blue** bars inside wall gaps.
- **Doors:** gaps in walls, sometimes a thin leaf line; swing arcs rarely drawn.
- **Floors:** textured. Yellow tile grid (living/dining), grey wood stripes (bedrooms), light-blue diagonal hatch (balconies/utility).
- **Furniture/fixtures:** purple/grey filled icons with dark outlines (beds, sofas, dining set, WC, basin, hob, sink, wardrobes).
- **Symbols:** red entrance triangle; shafts drawn as small boxes with an X.
- **Junk to remove:** green vertical banner "2 BED ROOM" (right edge), caption block "Typical Floor Type B2 / SALEABLE AREA 1,297 SQFT*" (bottom right), a large faint **"99acres.com"** watermark across the middle.
- Text uses mixed formats: `12'0"X14'0"`, `11'6" x 14'0"`, `3'7" WD.`, `5'0" WIDE`, vertical `UTILITY 3'7" WIDE`.

---

## 2. Architecture

```mermaid
flowchart LR
    A[original JPEG] --> S0[S0 normalise<br/>upscale + denoise]
    S0 --> S1[S1 colour layers<br/>Lab k-means + rules]
    S1 --> S2[S2 remove junk<br/>banner, caption, watermark]
    S2 --> S3[S3 walls] & S4[S4 windows] & S7[S7 text OCR]
    S3 --> S5[S5 doors / openings]
    S4 --> S5
    S5 --> S6[S6 rooms<br/>topology]
    S7 --> S6
    S6 --> S8[S8 fixtures]
    S6 --> S9[S9 symbols]
    S6 & S7 --> S10[S10 scale + consistency solver]
    S8 & S9 & S10 --> SC[(scene.json<br/>vector model)]
    SC --> R[S11 render<br/>SVG + PNG]
    R --> Q[S12 deterministic QA]
    Q -->|pass| C[compose: info strip + watermark<br/>existing] --> U[upload<br/>existing]
    Q -->|fail| RV[review/ + debug overlays<br/>+ editable scene.json]
```

**Two render modes**, chosen per plan by the confidence of the extraction:

| Mode | What it does | When |
|---|---|---|
| **A. Vector rebuild** (primary) | Everything is redrawn from `scene.json`: crisp, house style, SVG output | Wall vectorisation and room topology pass their confidence checks |
| **B. Raster restyle** (fallback) | Keeps the original pixels per layer and only recolours/cleans them: walls → charcoal, floors → flat, windows → grey, junk removed, text re-typeset | Vectorisation is unsure (curved walls, odd drawing style), but the layers separate cleanly |
| neither | → `needs_review` with debug overlays | Layers don't separate (scans, photos, unknown style) |

Central idea: **`scene.json` is the single source of truth.** Detection writes it, rendering only reads it.
A reviewer can fix one wrong dimension in `scene.json` and re-render (`--rerender`) without re-running detection.

---

## 3. Stage-by-stage method

All coordinates are kept in **original-image pixels (float)**. Work images are upscaled copies, and results
are divided back. That keeps every stage, the QA and the debug overlays in one frame.

### S0 Normalise

| Step | Technique | Notes |
|---|---|---|
| Decode | `cv2.imdecode`, to float32 | Keep original bytes for provenance |
| Work copy ×4 | `cv2.resize(INTER_LANCZOS4)` | ~3 000 px wide: thin strokes become several px wide, so morphology has room to work |
| JPEG deblock / denoise | `cv2.fastNlMeansDenoisingColored` (h≈5) **or** `cv2.bilateralFilter` / edge-preserving guided filter | Removes 8×8 block noise without rounding wall corners |
| Text crops for OCR | separate path: ×4 Lanczos + **unsharp mask** (`GaussianBlur` + `addWeighted`) | Sharpening helps OCR but hurts segmentation, so only OCR inputs get it |
| Optional | `cv2.dnn_superres` (FSRCNN/ESPCN ×4, needs `opencv-contrib`) | A small local upscaling network used **only for OCR input**, never for output pixels. Only worth it if the golden set shows a gain |

### S1 Colour layers (semantic segmentation without a model)

1. Convert to **CIE Lab** (`cv2.cvtColor(..., COLOR_BGR2LAB)`) and **HSV**. Lab distances follow perceived colour; HSV hue is easy for "blue/green/red" rules.
2. **Palette:** `cv2.kmeans` on Lab pixels (K≈12, k-means++), or **MeanShift** for automatic K. Gives this image's ink colours despite JPEG drift.
3. **Label each cluster** with profile rules (§5), for example:

| Layer | Rule (Prestige profile, tuned on the golden set) |
|---|---|
| `wall_ink` | L* < 35, chroma < 15 |
| `text_ink` | dark like walls, but in thin strokes (split from walls in S3 by stroke width) |
| `window` | HSV hue 95–125 (OpenCV 0–180 scale), S > 80 |
| `banner` | hue 40–80 (green), S > 100, large connected area touching an image edge |
| `entrance` | hue < 10 or > 170, S > 120 (red) |
| `furniture` | purple/grey clusters with medium L*, inside rooms |
| `floor_texture` | light, low-contrast clusters (yellow tiles, grey stripes, blue hatch) |
| `watermark` | very light grey, low chroma, fills a known text template (S2) |
| `background` | L* > 95, chroma < 5 |

4. Clean each binary layer: `morphologyEx(OPEN)` to drop specks, `CLOSE` to bridge JPEG gaps, `connectedComponentsWithStats` to drop components under an area floor.
5. Pixels that fit no cluster go to `unknown`. Their share feeds the confidence score; a large `unknown` share means the style is unfamiliar.

### S2 Remove junk (banner, caption, watermark, logos)

| Junk | Technique |
|---|---|
| **Plan bounding box** | Largest connected component of `wall_ink` after a big `dilate`, so the wall outline + balconies form one blob. Everything well outside it is a candidate for removal |
| **Green banner** | `banner` layer component, rectangle-like (`minAreaRect` fill ratio > 0.85), touching an edge → mask out |
| **Caption block** ("Typical Floor Type B2", "SALEABLE AREA …") | OCR text boxes **outside the plan bbox** + keyword rules (`TYPE`, `LEVEL`, `FLOOR`, `SALEABLE`, `AREA`, `SQFT`, `BED ROOM`) → drop. Text inside the bbox is never dropped by position alone |
| **"99acres.com" watermark** | (1) **Template matching** (`cv2.matchTemplate`, `TM_CCOEFF_NORMED`) against a stored watermark template at a few scales, which localises it. (2) Estimate its alpha by least squares and **invert the alpha blend**, the same maths as `tools/make_style_reference.unwatermark`. (3) Leftover → `cv2.inpaint(INPAINT_TELEA)` over the mask. In mode A most of this is moot: floors are re-filled flat and only extracted elements are drawn, so the watermark matters only where it touches walls/text, where thresholds hold because it is faint |
| Builder logos, URLs, phone numbers | OCR + regex (`www`, `http`, `.com`, phone patterns, `brand_words()` from `qa.py`) → mask + inpaint |

### S3 Walls

1. **Separate walls from text and thin lines by stroke width.**
   - `cv2.distanceTransform` on the dark mask; the DT ridge value ≈ half the stroke width.
   - Histogram of ridge values → two peaks (text/lines ≈ 1–2 px vs walls ≈ 3–7 px at ×1). **Otsu on that histogram** gives the split.
   - `morphologyEx(OPEN)` with a square kernel just under the thinnest wall removes text and furniture outlines. **Morphological reconstruction** (geodesic dilation of the opened image under the original mask, `skimage.morphology.reconstruction`) then restores the exact wall shapes without letting text back in.
2. **Vectorise (Manhattan-first).**
   - **Dominant orientation:** `cv2.createLineSegmentDetector` (LSD) or `HoughLinesP` on wall edges → angle histogram. Deskew by the peak if it is ≠ 0° (scans).
   - **Rectangle decomposition:** row-wise run-length encoding of the wall mask; merge vertically adjacent runs with the same span into rectangles; repeat column-wise; keep the decomposition with fewer rectangles. Walls become a set of axis-aligned rectangles.
   - **Snap:** cluster all x-edges and all y-edges in 1D (`scipy.cluster.hierarchy.fcluster` or DBSCAN, tolerance ≈ 1.5 px at ×1). Collinear walls align exactly, and T/L junctions meet without slivers.
   - **Non-Manhattan walls:** `findContours` + `approxPolyDP` (ε ≈ 1 px) polygon, angles snapped to multiples of 45° when within 3°.
   - Alternative or cross-check: **skeletonise** (`skimage.morphology.skeletonize` / `cv2.ximgproc.thinning`), build a graph of centre-lines (`skan` or own code), give each edge the DT thickness. Useful for wall-centre-line output (SVG) and thickness classes.
3. **Thickness classes:** per-rectangle short-side length → k-means into `outer` / `inner` / `thin` (railings, balcony outlines). A wall is **outer** if it borders the exterior region from S6. The renderer draws each class at a fixed house-style thickness, scaled from the measured one so proportions hold.
4. **Wall confidence:** IoU of the rasterised rectangles vs the wall mask (target ≥ 0.92) + share of wall pixels not covered by any rectangle.

### S4 Windows

- `window` layer → components → `minAreaRect`; keep long, thin ones (aspect > 3).
- Snap each to the nearest wall gap or wall rectangle with the same orientation; length = component length, snapped to the wall's edge clusters.
- Render as the house-style thin light-grey double line inside the wall thickness.
- Windows inside walls are also **gaps** for S5/S6: the wall line is closed through them for room topology.

### S5 Doors and openings

1. **Gap detection:** walk along each snapped wall line; a gap between two collinear wall rectangles with width **2'0"–4'6"** (in pixels via the scale from S10, or a profile default before the scale is known) and no window in it is a **door/opening candidate**. Wider gaps between rooms are **open passages** (no door).
2. **Leaf + swing detection** in a window around the gap on the thin-line layer:
   - **Leaf:** `HoughLinesP` / LSD for a straight segment of length ≈ gap width, one end at a gap jamb (the **hinge**).
   - **Arc:** edge points (Canny) → **RANSAC circle fit** (or `cv2.HoughCircles` on the local crop) with radius ≈ gap width, centre ≈ a jamb. Gives hinge side and swing direction (which room the arc lies in).
3. **When nothing is drawn** (common in these plans): config `door_swings`:
   - `"detected"` (default): draw a swing only where leaf/arc was detected; other gaps render as plain openings. Honest: nothing invented.
   - `"inferred"`: heuristic hinge (jamb next to the nearest perpendicular wall) and swing into the private room (bedroom/toilet side, from S6/S7 labels). Marked `inferred: true` in `scene.json`.
   - `"none"`: openings only.
4. **Main entrance:** the door gap nearest the red entrance triangle (S9).

### S6 Rooms (topology)

1. **Barrier mask** = walls ∪ windows ∪ thin lines from the wall layer, plus **closing segments** drawn across every door gap (S5). Rooms close, but door gaps don't merge rooms.
2. `cv2.connectedComponentsWithStats` on the **inverse** (4-connectivity, so diagonal leaks don't merge rooms).
   - The component touching the image border = **exterior**.
   - Components under `min_room_area` = shafts/ducts or noise (checked by S9's X detector).
3. **Room polygons:** `findContours` (`RETR_CCOMP`) → `approxPolyDP` → Manhattan snap to the wall edge clusters → `shapely.Polygon` (`buffer(0)` to repair).
4. **Assign labels:** each OCR text group (S7) goes to the polygon containing its centre (`shapely` contains, nearest polygon as fallback).
   - One label → named room. Two labels in one region (open-plan LIVING + DINING) → one region, both labels kept at their original positions.
   - **No label** → passage/lobby (small or long-thin) or `unlabelled` (counts against confidence).
   - A label in the exterior region → balcony with no outer railing detected → re-check thin lines, else review.
5. **Room kind** (drives floor colour): by label lexicon (`BAL`, `UTILITY`, `DECK`, `TERRACE` → "outdoor/service"); otherwise texture: hatch periodicity via **FFT** peak energy, **LBP** histogram (`skimage.feature.local_binary_pattern`) or **Gabor** filter-bank response compared against profile textures. Texture only decides floor tint, so a mistake here is cosmetic.

### S7 Text: OCR, correction, typesetting

This is the stage that decides whether we can publish, because exact text is what the image model got wrong.

1. **Isolate text ink:** dark, thin strokes (S3's stroke-width split), with walls and furniture removed. **Sauvola** adaptive binarisation (`skimage.filters.threshold_sauvola`) on the ×4 sharpened crop, so text on tiles/hatching turns into clean black-on-white.
2. **Detection:** RapidOCR's detector (already in use via `registry_ocr._get_engine`) on the whole cleaned plan, **plus** a classical cross-check: MSER (`cv2.MSER_create`) / connected components grouped into words by spacing. That finds tiny text the detector misses.
3. **Vertical text:** a word group with height ≫ width, or a rotated `minAreaRect`, is OCR'd **rotated 90° both ways**; keep the reading with the higher confidence and lexicon score (`UTILITY 3'7" WIDE`).
4. **Recognition with voting:** OCR each box on 2–3 variants (sharpened grey, Sauvola binary, ×6 upscale). Optional second engine: **Tesseract** (`--psm 7`, char whitelist `A-Z0-9'".-X× `). Majority vote per string, weighted by confidence.
5. **Labels: lexicon correction.** Fuzzy-match (Levenshtein, `rapidfuzz`) against a room vocabulary (`BED RM`, `MASTER BED RM.`, `BED ROOM -2`, `TOI.`, `TOILET`, `KITCHEN`, `LIVING`, `DINING`, `FOYER`, `BALCONY`, `UTILITY`, `WD.`, `WIDE`, `DRESS`, `SERVANT`, `POOJA`, `STUDY`, …). Accept a correction only when the distance is ≤ 1 and unambiguous, so `TOL` → `TOI.`. Anything else is kept as read and flagged when confidence is low.
6. **Dimensions: grammar + geometry.** OCR often drops `'` and `"` (`120X140`). Parse with a small grammar:
   `DIM := LEN ("X"|"x"|"×") LEN | LEN ("WD."|"WIDE")`, `LEN := feet ' inches "` with feet 1–40, inches 0–11.
   - Enumerate every feet/inch split of the digit string (`106` → `10'6"` or `1'06"`), drop invalid ones (inches > 11).
   - **Pick the split that best fits the room's measured size** using the plan scale from S10: (width_px, height_px) / px_per_ft ≈ (a, b).
   - Keep the **original separator style** (`X` vs ` x `), but print uppercase as the house style requires.
   - If two splits remain plausible, or the best one disagrees with geometry by > 12 %, **don't guess**: flag it (→ review).
7. **Pair labels with dimensions:** a dimension line directly below (or right of) a label within ~1.5 line heights → one room text block, same as the existing spec's `rooms[]`.
8. **Typesetting (render-time):**
   - Font: the bundled Inter (`info_strip_font_regular` path), uppercase, charcoal-grey.
   - **One font size per text class** for the whole plan (labels, dimensions), chosen as the largest size where every block fits its room.
   - Position: the original block centre (keeps the layout faithful). If the block would cross a wall or furniture, move it to the room's **pole of inaccessibility** (`shapely.ops.polylabel`).
   - Vertical text stays vertical only where it was vertical in the original.
9. **Output of S7 = the plan spec, without AI.** It has the same shape as `spec.PlanSpec` (rooms, bedrooms, toilets, extras, has_entrance_marker, text_to_remove, readable), so `spec.precheck()` and `qa.plan_details_check()` keep working unchanged.

### S8 Furniture and fixtures

Three options, selectable per profile (`fixtures = "trace" | "icons" | "none"`):

| Option | Technique | Pros / cons |
|---|---|---|
| **trace** (v1 default) | Inside each room: subtract the floor pattern (below), take the `furniture` layer + thin dark outlines → `Canny` → `findContours` → `approxPolyDP` (small ε) → draw as flat light-grey fill (#E6E6E6) + grey outline (#BDBDBD) | Faithful, no library needed; looks "traced", less crisp than icons |
| **icons** (v2) | Match each furniture blob to a small **SVG icon library** (bed, double bed, sofa, armchair, dining set, WC, basin, shower, sink, hob, wardrobe): **Hu moments** + **chamfer matching** (`distanceTransform` of icon edges vs blob edges) or ORB/AKAZE features, over rotations {0, 90, 180, 270} and flips; pose = `minAreaRect` of the blob. Replace the blob with the icon scaled into the blob's box | Crisp, consistent; needs the library and per-builder tuning. Pays off for Prestige because it reuses the same icons in every plan |
| **none** | Skip furniture | Cleanest, but less informative than the approved style |

**Floor-pattern removal** (needed for "trace" and for mode B):
- **Periodic patterns** (tile grid, wood stripes, hatch): 2D **FFT** of the room crop → find off-centre spectral peaks → **notch filter** → inverse FFT. Removes the pattern and leaves furniture.
- **Directional morphology:** opening with long thin line kernels (e.g. 1×25 and 25×1, and ±45° for hatch) isolates pattern lines, which are then subtracted.
- **Background estimate:** large-kernel median blur / morphological closing per room → subtract → residual = furniture + text.

### S9 Symbols

| Symbol | Technique | Render |
|---|---|---|
| Entrance triangle | `entrance` (red) layer → component → `approxPolyDP` with 3 vertices → orientation from the apex | Clean red triangle at the same spot |
| North arrow | Template match (multi-scale, rotation) against a few common templates; or OCR "N" next to an arrow-shaped contour | House-style arrow, same rotation |
| Shaft / duct (box with X) | Small closed region whose interior holds **two diagonal lines** (`HoughLinesP` angles ≈ ±45°) | Grey box with X |
| Stairs, lift (later projects) | Parallel-line groups (equal spacing via 1D FFT of a projection profile) | Stair hatch |

### S10 Scale and consistency solver

Each room with a parsed `a × b` dimension gives an estimate of **pixels per foot**:
`px_per_ft ≈ room_inner_width_px / a` and `≈ room_inner_height_px / b` (try both orientations, keep the better).

- **Robust fit:** median, or **RANSAC** on all estimates → one plan scale + inlier set.
- **Uses:**
  1. Picks the feet/inch split in S7 step 6 (iterate S7↔S10 twice: first scale from unambiguous dimensions, then resolve ambiguous ones).
  2. **Flags suspicious dimensions:** a room whose own estimate is > 12 % off the plan scale → `dimension_geometry_mismatch` (catches OCR errors like `5'0"` read as `5'6"`).
  3. Checks door widths (2'–4'6") and wall thicknesses (4.5"–9") for plausibility.
- Rooms where the drawn proportions don't match the written dimension (builders do round) only fail above the tolerance.

### S11 Render

1. **Frame:** crop to the plan bbox + symbols, add an even white margin (house style: plan centred), and scale so the long edge = `max_long_edge` (2048).
2. **`scene.json` → SVG** (written by our own code, plain string building, no dependency). It is also stored as the vector deliverable (decision D5).
3. **PNG:** Pillow drawing at **4× supersampling**, then `LANCZOS` down (Pillow polygons aren't antialiased; supersampling fixes that with no Cairo dependency on Windows). Text via `ImageFont.truetype` (Inter). Alternatively `skia-python` or `resvg` to rasterise the SVG directly, if pixel-identical SVG/PNG matters.
4. **Layer order:** white → room floors (#F2F2F0) → balcony/utility/shaft floors (light grey + thin outline) → fixtures → windows (double grey lines) → walls (#2B2B2B; outer thicker than inner) → door leaves + quarter-circle swings (#12B981) → shaft X → text → entrance triangle, north arrow.
5. **Mode B (raster restyle):** start from the cleaned original at ×4. Paint each layer mask in its house colour (walls → #2B2B2B, floors → #F2F2F0, windows → grey, junk → white via inpaint), text re-typeset as in S7.8 over a white-filled text box, then downscale.
6. Output → existing `watermark.compose()` (info strip + logo), unchanged.

### S12 Deterministic QA (replaces the Gemini vision check)

All checks are computed; nothing is "judged". Thresholds go in `[qa_cv]`.

| Check | How | Pass when |
|---|---|---|
| **Text confidence** | every label/dimension has OCR confidence ≥ τ and a grammar/lexicon-valid parse | no unresolved text |
| **Dimension ↔ geometry** | S10 residuals | every dimensioned room within 12 % of plan scale |
| **Round-trip OCR** | OCR the rendered PNG, compare to `scene.json` text | 100 % match (catches font/fit bugs, should never fail) |
| **Wall fidelity** | rasterise scene walls back into the original frame → **IoU** with the S3 wall mask; **chamfer distance** of edges | IoU ≥ 0.90, mean chamfer ≤ 1 px |
| **Coverage** | share of original non-background ink not explained by any scene element (walls, windows, text, fixtures, symbols, removed junk) | ≤ 3 % |
| **Topology** | every room region has a label (except passages); every label lies in a room; no room touches the exterior without an outer wall/railing | true |
| **Plan details** | bedrooms / toilets / extras counted **from the S7 labels** → existing `plan_details_check` logic vs `plan_context` | as today; a mismatch with the listing → `source_details_mismatch` |
| **Branding** | rendered text comes only from the whitelist + room text; `brand_words()` check on the scene text | none |

Failures go to `review/<key>/` as today, plus the debug overlays (§6) and `scene.json`.

---

## 4. Integration with the existing code

| File | Change |
|---|---|
| `homish_enrich/cv/` **new package** | `normalise.py` (S0), `layers.py` (S1), `cleanup.py` (S2), `walls.py` (S3), `openings.py` (S4+S5), `rooms.py` (S6), `text.py` (S7), `fixtures.py` (S8), `symbols.py` (S9), `scale.py` (S10), `scene.py` (dataclasses + JSON I/O), `render.py` (S11, SVG + PNG), `qa.py` (S12), `profiles.py` (§5), `debug.py` (§6) |
| `homish_enrich/floorplans.py` | `FloorPlanStage._process`: if `[floorplans] engine = "cv"`, call `cv.redraw(src, ctx, profile)` → `(png, svg, scene, qa)` instead of the `edit_image` / `vision_check` loop. No retry loop: a deterministic engine gives the same answer twice. `_spec` comes from S7 instead of Gemini. `self.vertex` is no longer required for floor plans |
| `homish_enrich/qa.py` | `plan_details_check` gets its counts from the scene (adapter) instead of `vision["result"]` |
| `homish_enrich/manifest.py` | entries record `model = "cv-<engine_version>"`, `prompt_version = "fp-cv1"`, `profile`, per-check scores. The existing `_accept()` cache rules work unchanged. `keep_published_*` keeps today's Gemini images until CV versions pass |
| `_publish` | also writes `floorplans_homish/svg/<slug>_<sha8>.svg` and uploads it (optional `homish.svg_url` in `project.homish.json`) |
| `enrich.py` | `--engine cv|vertex` override; `--rerender <review dir>` (render an edited `scene.json` without detection); `--debug` (write overlays); `--check` no longer needs GCP for `--only floorplans --local` |
| `enrich.config.toml` | new keys, below |
| `tools/calibrate_profile.py` **new** | builds or updates a builder profile from a few sample plans (§5) |

```toml
[floorplans]
engine = "cv"                 # "cv" | "vertex"
prompt_version = "fp-cv1"

[cv]
work_scale      = 4           # S0 upscale factor for processing
render_supersample = 4
fixtures        = "trace"     # "trace" | "icons" | "none"
door_swings     = "detected"  # "detected" | "inferred" | "none"
fallback_mode_b = true        # raster restyle when vector confidence is low
profiles_dir    = "assets/cv_profiles"
debug           = false

[qa_cv]
min_text_conf      = 0.80
dim_scale_tolerance = 0.12
min_wall_iou       = 0.90
max_chamfer_px     = 1.0
max_unexplained_ink = 0.03
```

---

## 5. Builder profiles and calibration

A **profile** (`assets/cv_profiles/<builder>.toml`) holds everything style-specific:
layer colour ranges (Lab/HSV), wall-thickness range, junk templates (banner position/colour, caption keywords,
watermark template image), floor-texture signatures, icon-library mapping, symbol templates.

- **Selection:** by `hero.builder` from `project.json`; else **auto-match**: compute the image's k-means palette and compare it to every profile's palette (**Earth Mover's Distance** on Lab histograms, `cv2.EMD`) → nearest profile above a similarity floor; else `generic`.
- **`generic` profile:** no colour assumptions. Walls = Otsu dark + stroke width; windows/doors via gaps only; furniture `none`. Most unknown builders end up in mode B or review, which is correct.
- **`tools/calibrate_profile.py <images…>`:** runs S1 on 3–5 sample plans, prints clusters with swatches, asks (or reads a small YAML) which cluster is which layer, extracts the watermark template by **median-stacking** the samples (the plans differ and the watermark doesn't, so the median keeps the watermark), and writes the profile.
- The 99acres watermark is the same across builders, so it lives in a shared `_99acres.toml` that profiles include.

---

## 6. Debug output (needed to tune and to review)

With `--debug` (always for `needs_review`), `review/<key>/` or `debug/<key>/` gets:

| File | Shows |
|---|---|
| `00_input.png` | the original |
| `01_layers.png` | every pixel coloured by its S1 layer, plus an `unknown` heat map |
| `02_cleaned.png` | after junk removal (banner, caption, watermark gone) |
| `03_walls.png` | wall rectangles (outer/inner/thin colours) over the faded original |
| `04_openings.png` | windows, door gaps, detected leaves/arcs, inferred swings dashed |
| `05_rooms.png` | room polygons in random colours + assigned labels |
| `06_text.png` | OCR boxes coloured by confidence, with parsed text and the scale residual per dimension |
| `07_render.png` | final render |
| `08_diff.png` | original walls (red) vs rendered walls (green) overlaid: yellow = match |
| `scene.json` | the editable vector model |
| `qa.json` | every S12 metric |

---

## 7. Dependencies

Already installed: `opencv` 4.10, `scikit-image` 0.24, `scipy`, `scikit-learn`, `shapely`, `numpy`, `Pillow`, `rapidocr-onnxruntime`.

Add to `requirements.txt`:

```
opencv-python-headless>=4.10   # pin it explicitly (it is only installed transitively today)
scikit-image>=0.22
shapely>=2.0
scipy>=1.11
rapidfuzz>=3.0                 # lexicon correction for room labels
# optional
opencv-contrib-python-headless # ximgproc thinning, dnn_superres (replaces the plain opencv wheel; don't install both)
pytesseract                    # second OCR engine for voting (needs the Tesseract binary)
skan                           # skeleton → graph, if wall centre-lines are wanted in the SVG
```

`google-genai` stays only for the description stage.

---

## 8. Testing

- **Golden set** (extends §9 of the Vertex plan): all 16 Prestige Shantiniketan + the Prestige Falcon City sources, plus 10 from other builders. For each, a **hand-checked ground-truth `scene_truth.json`** (room labels + dimensions exactly, bedroom/toilet counts, wall mask from a manual threshold-and-touch-up). Ground truth for text can start from today's Gemini spec cache, **corrected by a person**.
- **Metrics per stage**, tracked over time so a profile change can't silently regress:
  - text: exact-match rate of labels and dimensions (target 100 % on published plans; anything below → review, never published);
  - walls: IoU vs ground truth;
  - rooms: count accuracy, label-to-room assignment accuracy;
  - publish rate: share of plans that pass S12 without a person.
- **Unit tests** (offline, in `tests/`): dimension grammar (`120X140`→`12'0"X14'0"`, `106`→`10'6"` with geometry, ambiguous → flagged), lexicon correction (`TOL`→`TOI.`, `BEDRM`→`BED RM`, no correction at distance 2), rectangle decomposition on synthetic masks, snapping, door-gap detection, render round-trip OCR, `scene.json` load/save, `--rerender`.
- **Synthetic tests:** render known scenes in the *99acres/Prestige* style (tile patterns, blue windows, JPEG quality 60, watermark), then run the pipeline and compare with the known scene. Gives exact ground truth for edge cases (vertical text, L-shaped rooms, skew).
- **Visual acceptance:** side-by-side sheet (original | CV render | diff) for every golden plan, reviewed before switching `engine = "cv"` on.

---

## 9. Phases

| Phase | Work | Done when |
|---|---|---|
| **C1 Skeleton + debug** | `cv/` package, `scene.py`, `debug.py`, S0, S1, engine switch in `floorplans.py` | `01_layers.png` separates walls / windows / text / furniture / floors / junk cleanly on all 16 Prestige plans |
| **C2 Text** (highest value) | S7 + S10: OCR voting, lexicon, dimension grammar, scale solver | Every label + dimension on the 16 plans exact, or flagged. **Zero wrong-but-confident readings** |
| **C3 Walls, openings, rooms** | S2, S3, S4, S5, S6, S9 | Wall IoU ≥ 0.92, correct room count + label assignment on all 16 |
| **C4 Render (mode A)** | S11 SVG + PNG, house style, `compose()` integration | Renders look like `assets/floorplan_style/homish.png` with exact text; SVG opens in a browser |
| **C5 QA + review flow** | S12, review folder, `--rerender` | Bad plans land in review with overlays; editing `scene.json` + rerender publishes |
| **C6 Fixtures** | S8 `trace`, floor-pattern removal | Furniture visible and clean, no tile/hatch residue |
| **C7 Mode B fallback** | raster restyle | Plans that fail vectorisation but separate cleanly still publish |
| **C8 Profiles** | `profiles.py`, `calibrate_profile.py`, `generic`, second builder | A non-Prestige project runs with a calibrated profile |
| **Later** | S8 `icons` library; stairs/lift; multi-unit/cluster plans; Gemini as an optional *second-opinion* text reader for flagged dimensions only | — |

Recommended order: **C1 → C2 → C3 → C4 → C5**. That already replaces the image model for Prestige. C6–C8 widen coverage.

---

## 10. Risks and limits

| Risk | Mitigation |
|---|---|
| Tiny, blurry text (7–9 px) is the hardest part; OCR alone may not reach 100 % | Multi-variant voting + lexicon + **geometry check** + "never guess" rule. Unresolved → review with an editable `scene.json` (fixing one string is a 10-second job) |
| Every builder draws differently | Profiles + calibration tool + `generic` fallback + mode B. Coverage grows per builder; it is not universal on day one |
| Door swings are rarely drawn in the originals | Default `door_swings = "detected"`: openings without swings are honest. The approved Gemini example has swings the source never had |
| Furniture "trace" looks less polished than the AI's icons | `icons` option in a later phase; `none` stays available |
| Curved / diagonal walls, cluster plans, 3D-ish renders | Polygon fallback in S3, mode B, then review |
| Scanned / photographed plans (skew, perspective, uneven light) | Deskew (LSD angle histogram); perspective via `findHomography` on the outer wall quad; background flattening (large-kernel division normalisation) before S1. Otherwise review |
| Copyright (decision D1 of the Vertex plan) | Unchanged: a faithful redraw is still derived from the builder's drawing. Provenance (`source_url`, `source_sha256`) stays in the manifest |

---

## 11. Open questions

1. Door swings: keep `"detected"` (honest, fewer swings than the approved example) or accept `"inferred"`?
2. Furniture: `trace` for v1, or skip furniture until the `icons` library exists?
3. Should the SVG be published (`homish.svg_url`) or only kept internally for now?
4. Is a person available to correct flagged text in `scene.json`? That decides how strict `min_text_conf` can be.
5. Keep the Gemini engine as `engine = "vertex"` for builders without a profile, or go CV-only and send those plans to review?

---

## 12. Implementation status & notes (Nov 2026)

| Stage | Where | Notes |
|---|---|---|
| S0 normalise | `cv/normalise.py` | NL-means denoise at 1x, LSD/Hough deskew, x4 work copy, sharpened OCR variants |
| S1 layers | `cv/layers.py` | Lab/HSV rules from the profile; JPEG colour fringe around walls masked out |
| S2 junk | `cv/cleanup.py` | plan bbox, banner blocks, caption/brand OCR; watermark template matching + alpha inversion (only with a hand-made template, see below) |
| S3 walls | `cv/walls.py` | stroke split (Otsu, capped at the profile minimum), H/V openings, run-length rectangle cover, span-limited 1D snapping, sliver removal, outer/inner classes; IoU with 1 px boundary tolerance |
| S4/S5 openings | `cv/openings.py` | windows snapped into the wall band; door gaps by ray casting from wall ends; swings by arc + leaf + control-ring test (searches hinge offset and radius) |
| S6 rooms | `cv/rooms.py` | components of walls + windows + gap closures + thin **partitions** (wall-to-wall lines that are not part of a 4+ line floor pattern); exterior second pass for balconies |
| S7 text | `cv/text.py` | OCR at x1/x2/x3 + x4 crop + rotations for vertical text + recovery of missed text from ink components; IoU grouping; lexicon segmentation (own Levenshtein, no rapidfuzz needed); feet/inch grammar; `3'7" WD. BAL` split |
| S8 fixtures | `cv/fixtures.py` | "trace": periodic floor patterns removed, silhouettes + detail strokes |
| S9 symbols | `cv/symbols.py` | entrance triangle, shafts (box + both diagonals), north from a lone "N" |
| S10 scale | `cv/scale.py` | RANSAC over single-label rectangular rooms; picks dimension readings; flags misreads |
| S11 render | `cv/render.py` | Pillow x3 supersampled PNG + hand-written SVG from one shared text layout |
| S12 QA | `cv/qa.py` | all checks from §3 S12; source mismatch only when the drawing was fully read |
| scene / profiles / debug | `cv/scene.py`, `cv/profiles.py`, `cv/debug.py` | `assets/cv_profiles/{_99acres,generic,prestige}.toml`; overlays 00–08 |
| integration | `floorplans.py`, `enrich.py` | `--engine`, `--debug`, `--rerender`; no Vertex client is created for cv floor plans |
| calibration | `tools/calibrate_profile.py` | palette (for EMD matching) + threshold suggestions |

**Results on the 16 Prestige Shantiniketan plans (fp-cv1):**
- All 16 vectorise (mode A): wall IoU 0.975–0.9995, chamfer < 0.5 px, unexplained ink ≤ 3.4 %.
- Large labels and most dimensions read exactly (e.g. `LIVING 11'6"X20'8"`, `KITCHEN 8'6"X10'10"`).
- **0 of 16 pass QA automatically.** Every plan goes to review with specific reasons, almost all
  about the 7–9 px text: small `TOI.` labels and their dimensions, genuinely ambiguous digits
  (`11'6"` vs `11'8"`), and one plan whose bedroom labels don't read at all. This is the "never
  guess" rule working as intended (§10 risk 1); a person fixes a scene in about a minute and
  `--rerender` publishes it (tested on a real plan).
- About 13 s per plan (OCR is ~75 % of it and runs behind one shared lock).

**Decisions / differences from the plan above:**
1. The **median-stacked watermark template** (§5) does not work: one builder's plans share layouts,
   so walls align and survive the median, while the faint watermark doesn't. Removed from the
   calibration tool. Mode A doesn't need it; for mode B, cut a template by hand.
2. Gap limits come from the inner-wall thickness (2.5–12x, about 1–4.5 ft). Wider openings stay
   open passages; an entrance wider than about 12 wall thicknesses is not closed.
3. Geometry disagreement blocks only readings the OCR itself was unsure of (conf < 0.85). A
   unanimous reading that disagrees with its region usually means the region isn't the room (open
   wardrobe niche); it is noted as `dimension_region_differs`.
4. Unlabelled regions under 25 sq ft are closets and need no label.
5. A Sauvola-binarised crop vote is implemented but off (`[text] binarised_vote`): on this set it
   lowered agreement.
6. `keep_published_*` is empty in `enrich.config.toml`, so the cv engine replaces the Gemini images.

**Known gaps (next work):** the room region sometimes doesn't close (rendered without a floor fill),
occasional false door arcs, rough traced furniture (`icons` mode not built), OCR recall on the
smallest text, and a per-builder golden set with hand-checked `scene_truth.json`.

---

## 13. fp-cv2: icon library, railings, composed SVG (Nov 2026)

Goal: look like the approved Homish redraw (`floorplans_homish/2bhk-2t-1359sqft-type10_*.png`) while
staying faithful to the 99acres original.

**Icon library** - `homish_enrich/cv/icons.py`, catalogue in `assets/floorplan_icons/` (19 SVGs +
`icons_sheet.png`, regenerate with `python tools/export_icons.py`): bed (single/double by width), side
table, wardrobe (hanger "V" marks toward the wall), sofa, armchair, coffee table, sofa set, chair, dining set
(4/6 seats), WC, basin, shower, counter, sink, hob, washing machine, TV unit, desk, plant. Icons are vector
primitives in feet with the back on the wall, so PNG and SVG share them.

**Furniture placement** - `homish_enrich/cv/furnish.py` (`[cv] fixtures = "icons"`, the default):
- evidence per room: solid blobs (outline closing + hole filling against the walls, never the room itself) and
  a rectangle finder (pairs of parallel segments, dashed / three-sided outlines accepted - bed edges parallel to
  the floor stripes are lost with the stripes);
- each blob takes the type of the nearest label (open-plan foyer / living / dining in one region);
- rules in feet: bed (head = a side where the bed length is plausible <= 7.5 ft, then the side with pillow
  ink, then the nearest wall; foot anchored to the outline), side tables, wardrobes (>= 3.5 ft along a wall),
  sofa set / sofa / armchair / TV unit, dining set from the chairs, shower (<= 4.2 ft, <= 38 % of the toilet),
  WC / basin, kitchen counters from ink along each wall + sink + hob (circle cluster), washing machine;
  small wall-side niches beside living / bed areas are drawn side tables;
- overlap suppression (sink / hob on counters and side tables by a sofa set are allowed).
Nothing is placed without evidence, except a potted plant on balconies (`[cv] decor = true`).

**Rendering** - balconies and utilities get a light floor and a double-line railing border; ducts with an X
become shaft symbols; subtle floor textures (`[cv] floor_texture`): planks in bedrooms, tiles in wet areas and
kitchens, deck slats on balconies; regular-weight text; vertical text drawn in its own reading direction
(`TextBlock.rotation`); a floor seam closes hairline gaps between regions.

**Text** - tall boxes are split into ink columns (a vertical label and its dimension are separate lines),
each read in both rotations; labels need a real room word (`3 WD` is not a label); abbreviations keep their
full stop (`TOI.`, `RM.`, `BAL.`); votes ignore spaces and the spaced spelling is shown (`BED ROOM-2`); a label
carries at most one number.

**Strip + watermark everywhere** - `watermark.compose_svg()` gives the SVG the same info strip, corner logo and
faint centre mark as the PNG. Review folders hold `render.png` / `render.svg` (exactly what would be published)
and `plan.png` / `plan.svg` (bare redraw).

**Walls** - isolated small dark scraps (handles, lamps) are no longer vectorised as walls; unlabelled niches
that touch the outside through a small gap are kept as closets with a floor.

Tests: 67 offline (`tests/test_cv.py`, `tests/test_enrich.py`) - icon bounds and rotation, rectangle finder,
bed head choice, room types, vertical text split + direction, spaced-label votes, composed SVG matches the PNG
canvas, review outputs.

**Still open:** OCR recall on the smallest text (all 16 plans still go to review, now with readable,
furnished previews), hob / WC recall where outlines are faint, shafts whose X is too faint to detect.

---

## 14. fp-cv3: symbol templates, placement solver, icons v2, CAD output (Nov 2026)

Sources reviewed: the ArtCraft team's open-source repos (github.com/storytold). ArtCraft itself is a
generative-AI studio and is **not used**. Useful, deterministic material came from:

| Source | Taken | Where |
|---|---|---|
| VectorCraft Image Trace (`crates/trace`) | JPEG block-grid detection + ramp deblocking; sub-pixel edges from anti-aliased coverage (ideas, re-implemented) | `normalise.deblock`, `walls.refine_subpixel` |
| CADCraft (`crates/doc/src/library.rs`, sample apartment) | PAT hatch engine + standard patterns (values, MIT/Apache); AIA layers, 3-line glazing, door leaf + arc, room schedule | `hatch.py`, `dxf.py`, `Scene.room_schedule` |
| craft-fonts | Inter Regular / SemiBold / Bold (OFL) - the config always named them, the files were missing | `assets/fonts/` |
See `THIRD_PARTY_NOTICES.md`.

**Icon location and alignment (image processing):**
- **Builder symbol templates** (`cv/templates.py`, `tools/harvest_templates.py`): the builder's own WC,
  basin, hob, sink, chair and dining-set symbols, cut once (`assets/cv_profiles/templates/prestige/`), are
  found on every plan by normalised cross-correlation on a background-flattened ink image (white top-hat),
  4 rotations x 3 scales around the plan's px/ft, only in rooms of the right type, with NMS and per-room
  caps (one hob / sink per kitchen, one WC per toilet). The matched rotation gives the wall side. On the
  16 Prestige plans: hob + sink in every kitchen, WC in most toilets (two template families, 2 BHK and G2),
  dining sets at their true size (score 0.99 on the source plan).
- **Template-first furnishing**: symbol hits come first; a guessed item of the same kind in the same room
  is dropped; kitchen counters are anchored on the walls a found sink / hob backs onto.
- **Placement solver** (`cv/refine.py`, CAD object-snap idea): back edge snapped flush to the room's
  facing wall or partition (per-item gap), smallest shift along the wall that keeps the item inside its
  room (inner niches included), clear of door swings and opening walkways and of placed items; template
  items placed first, side tables move with their bed, beds / dining / TV units centred on their wall
  segment, 1-inch grid.
- **Rendering**: z-order (counters under sinks and hobs), text halo in the floor colour (a CAD
  background mask), Inter everywhere.

**Icon library v2** (`cv/icons.py`, catalogue `assets/floorplan_icons/`: 27 SVGs, `icons_sheet.png`,
`library.json`, `homish_icons.dxf` block library): richer bed / sofa / wardrobe / WC / basin / shower / sink /
hob, new bathtub, fridge, vanity, dressing table, shoe rack, rug, round dining, plant variant; metadata
(category, AIA layer, default size, rooms).

**Floor finishes** (`cv/hatch.py`): PAT engine; HM-PLANK (staggered joints) in bedrooms along the long
side, HM-TILE12 in wet areas / kitchen / utility set out from the room corner, HM-DECK on balconies.

**CAD output** (`cv/dxf.py`): R12 DXF per plan (`review/<key>/plan.dxf`, `floorplans_homish/dxf/`,
upload with `[cv] publish_dxf`): walls as SOLIDs, windows in 3 lines, door LINE + ARC, room boundaries,
labels as TEXT, floor hatch lines, every furniture icon a BLOCK + INSERT on its AIA layer. Validated with
an independent R12 reader / renderer.

**Room schedule**: `project.homish.json` -> `images_2d[].homish.rooms`: labels, dimensions, area (from the
written dimension, else measured at the plan scale) and whether it counts as carpet area.

Tests: 86 offline (`tests/test_cv.py`, `tests/test_cv_craft.py`, `tests/test_enrich.py`).

**Still open:** OCR recall on the smallest text (plans still go to review); one plan's master bedroom
outline leaks to the outside (no floor fill); a third template family would cover the remaining WCs;
counter / wardrobe detection where outlines are faint.

---

## 15. fp-cv4: Falcon City round - geometry first, symbols checked by shape (Nov 2026)

Reference: Prestige Falcon City (`review/fp_60adf91a.../render.svg`) - a 1200 px, glossy, tiled drawing
style next to the 900 px Shantiniketan one. Planning references used for the rules below: NKBA kitchen &
bath planning guidelines (WC centreline 15 in min / 18 in recommended, 21 in min / 30 in recommended clear
floor in front of a WC or basin, 36 in kitchen work aisle), Indian mattress sizes (36 / 42 / 54 / 60 / 72 in
wide, 75 / 78 / 81 in long), Neufert-style circulation (24 in at a bed's foot and in front of wardrobes).
No openly licensed plan-view furniture library fits (CubiCasa5K and similar are datasets, not symbol
libraries), so the icon library stays our own.

**Geometry**
- **Canonical size** (`normalise.canonical_size`): every plan is brought to ~900 px on the long edge
  (LANCZOS + light sharpen up, AREA down) so all thresholds see the same stroke widths.
- **OCR first**: text is read before walls; its boxes are masked out of the wall image (Falcon's bold room
  names were being vectorised as walls).
- **Stacked strips** (`walls.merge_stacked`): a slanted wall end split the run-length cover into thin
  strips that the sliver filter dropped; touching strips with matching extents are joined (wall IoU on
  Falcon 0.75 -> 0.985; Shantiniketan unchanged).
- **Glazing in gaps** (`openings.split_glazing`): a wall gap crossed by thin parallel lines along >= 70 % of
  its length is a window; only empty gaps up to door width are doors.
- **Entrance triangle**: the red marker must fill >= 75 % of its minimum enclosing triangle (terracotta
  tiles and red furniture no longer qualify).

**Symbols (template matching, `cv/templates.py`)**
- Templates per drawing style: Falcon WC (2), basin (square, L, dark counter), hob (steel, grey), sink, bed
  (2 styles), side table - cut from the canonical plans with `tools/harvest_templates.py`.
- **Shape check after the correlation peak** (`stroke_stats`): the patch's ink contrast must reach 25 % of
  the template's and >= 50 % of the template's strokes must have image ink within 2 px (beds: 70 %). A door
  swing arc or a label's letters correlate with half a basin; they don't cover its strokes.
- **Search boxes padded by half a foot**: symbols stand flush with the wall, the room outline is traced a
  pixel or two inside them.
- **Twins**: a second basin in a room must score >= 85 % of the first and stand beside it on the same wall
  (double vanity); two side tables must be >= 3 ft apart (they flank the bed).
- **Labels**: a hit covered >= 20 % by a read room label / dimension is rejected (beds excepted).
- **Split rooms**: an unlabelled half (shower step line) or a counter strip drawn as a closed box takes the
  type of the toilet / kitchen / utility it shares an edge with; per-room caps hold across the parts.

**Placement and sizes**
- **Bed head against a wall** (`furnish._head_side`): plausible sides (bed <= 7.5 ft long) -> walled sides
  (<= 1.2 ft) -> pillows: the band just inside the head edge that differs most from the bed body (outlined
  pillows on a plain sheet or light pillows on a filled bedspread), wall pixels excluded -> nearest wall.
- **Standard sizes** (`icons.STANDARD`, `icons.MAX_SIZE`): a detected item snaps to the nearest catalogue
  size within 30 % (back edge kept), and is cut back to the largest real item of its kind (a dining set
  that took in the rug, a bed with its bedspread); floating items shrink about their centre.
- **Clearance zones** (`refine.CLEARANCE`, `front_zone`): clear floor in front of each placed item
  (WC / basin 21 in, bed foot and wardrobe 2 ft, counter 3 ft); later items stay out of it.

Results (16 Shantiniketan + 9 Falcon plans): Falcon kitchens get exactly one hob and one sink, toilets
their WC and basin on the right wall, beds head-to-wall with side tables; the false basins on door arcs /
labels and the extra hobs are gone. Tests: `tests/test_cv_fit.py` (17) + the earlier suites.

**Still open:** on some Falcon plans (e.g. `9cede431`) interior walls with furniture against them are
missed, and spaced labels ("BED ROOM") or small dimensions are misread - those rooms get no furniture and
go to review. A third bed / WC template family would lift recall on the remaining plans.

### 15.1 Beds in every bedroom (Falcon City review, Nov 2026)

Problem seen on the regenerated Falcon plans: bedrooms without beds, and beds drawn far too small. Causes:
1. **Wrong scale.** The 99acres sources are ~330 px thumbnails; OCR misreads ("9'3"X56'3"") agreed with each
   other as well as the real readings did, and the solver took the wrong pair (5.2 px/ft instead of 19) ->
   tiny beds. Two plans had no scale at all and fell back to wall thickness.
2. **Undetected beds.** Bed symbols in these thumbnails match neither the templates nor the blob rule.
3. **Labels in no room.** A missed window or an open corner made the room leak into the outside, so its label
   had no room; and some labels were never read ("M.BED ROOM").

Fixes:
- **Scale** (`scale.plausible_dim`, `plan_bounds`, `from_area`): readings impossible for the room (side > 40 ft,
  a wet room > 14 ft) are not used to fit the scale and lose the dimension vote; estimates outside the plan's
  plausible range (long side 18-110 ft) are dropped; ties go to the tighter cluster. With no two rooms in
  agreement, a single room whose written shape matches its drawn one (ratio error <= 5 %) sets the drawing
  scale; else the listing's area against the drawn floor (carpet 1.0, built-up 0.85, super built-up 0.70).
- **Planned bed** (`furnish.plan_bed`) when no bed symbol is found - interior-design rules:
  head against a solid wall, not the door's wall, preferably not under a window, not straight in line with the
  door; the largest standard bed (king in a master bedroom, then queen / double / single) leaving a 24 in
  walkway beside it and 24-36 in at its foot; slid along its wall to keep the bed and its foot walkway out of
  door swings and clear of the wardrobe; side tables (18 in) at the head when they fit.
  **Pairing:** two side-table symbols on one wall, a bed's width apart, mark the head wall - the bed goes
  between them. Side tables not beside a bed head are stray matches and go (`_bedside_only`).
- **Leaking rooms** (`rooms.segment` 3rd pass, `rooms.recover`): gaps between collinear wall ends are bridged
  (horizontal walls along x, vertical along y); a region enclosed that way becomes a room only if it carries a
  label. For a label still in no room, the bridging grows (10-25 % of the plan) until the label is enclosed in
  a region of room size.
- **Unread bedrooms** (`furnish._unread_bedrooms`): when the listing has more bedrooms than labels were read,
  the largest unlabelled rooms of bedroom size (90-260 sq ft, >= 8.5 ft across, nearly rectangular, not the
  living) are searched and furnished as bedrooms.
- **Dining:** 8 x 6.5 ft at most; the set keeps ~1.5 ft beyond its drawn chairs inside the room for pulling
  chairs out (36 in from the table edge).

Result: all 9 Falcon plans - every bedroom with a readable label or a matching count has a bed of standard
size (scales 16.8-20.5 px/ft, was 5.2 / none); Shantiniketan: every plan now has as many beds as bedrooms.

References: Merrell et al., "Interactive Furniture Layout Using Interior Design Guidelines" (SIGGRAPH 2011 -
clearance, circulation, pairwise relationships, alignment, focal point); Yu et al., "Make it Home" (SIGGRAPH
2011); bedroom clearance guides (24 in beside, 36 in at the foot; bed on the longest unbroken wall, not in the
door line); dining clearance (36 in around the table, 24 in minimum to pull a chair out). Vastu (head to south
or east) needs a north arrow and is not applied.

**Still open:** dimension misreads with no correct OCR alternative ("8'3"X56'9""); a bedroom whose label is
unread *and* whose walls are broken (Falcon `15909…` M.BEDROOM).
