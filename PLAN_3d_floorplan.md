# 3D Floor Plans without Generative AI

**Scope:** for every floor plan the OpenCV engine redraws in 2D (`PLAN_cv_floorplan_redraw.md`), also produce
**3D views** (an axonometric "dollhouse" view and a 3D top view) and a **3D model** (glTF 2.0 `.glb`) for an
interactive viewer. Same rules as the 2D redraw: no generative AI, no API calls, deterministic (same input →
byte-identical output), runs offline on a CPU.

**Status:** ✅ implemented: `homish_enrich/cv3d/`, `[floorplans_3d]` in `enrich.config.toml` (on by default),
`tools/render_3d.py`. Tests: `python -m unittest tests.test_cv3d -v` (20 offline tests).

---

## 1. Key decision: extrude the 2D scene, don't detect again

The 2D engine already measures everything a 3D model needs and writes it to `scene.json`:

| 3D needs | Already in the scene (2D engine) |
|---|---|
| wall footprints + thickness classes | `walls[]`: snapped axis-aligned rectangles, outer / inner / thin (wall IoU 0.975-0.9995 on the golden set) |
| openings | `doors[]`, `windows[]`: **gaps between wall rectangles** (checked on all 25 stored scenes: zero overlap with walls) |
| door hinge + swing side | `doors[].hinge / swing` (detected arc / leaf, or inferred) |
| rooms + their type | `rooms[].polygon` + OCR labels → `render.room_kinds` (bedroom / toilet / kitchen / balcony ...) |
| furniture with real sizes | `fixtures[]`: icon, centre, size along / away from the wall, rotation; snapped to standard sizes |
| real-world scale | `px_per_ft` (from the written dimensions, RANSAC) |

So the 3D stage is a **pure function of the scene**. Consequences:
* nothing new can be misread: a 3D view is exactly as right as its 2D plan;
* a reviewer's fix to `scene.json` (a label, a dimension) flows into the 3D output too;
* a new 3D style rebuilds from the stored scene in seconds, without redrawing the plan;
* because openings are gaps, walls are built by extrusion + lintels / sills: **no mesh booleans** (no CSG
  library, no non-manifold failures).

---

## 2. Tools, libraries and open-source projects reviewed

| Tool | What it is (licence) | Verdict |
|---|---|---|
| **Blender** + `bpy` (GPL), add-ons Archipack, Bonsai / BlenderBIM | Full 3D suite, Cycles / EEVEE renderers, scriptable headless (`blender -b -P`) | Best possible image quality, but a ~300 MB+ install per worker, minutes per plan for path-traced renders on a CPU, and GPU/driver dependence for EEVEE. **Not used in the pipeline.** The GLB we export imports into Blender directly, so a "photoreal" tier can be added later without changing anything upstream. |
| **FloorplanToBlender3d** (open source) | OpenCV wall detection from a plan image → Blender extrusion | Same idea as ours (detect → extrude), but its detection is far simpler than our 2D engine and it needs Blender. Confirms the approach; nothing to reuse. |
| **Sweet Home 3D** (GPL, Java) | Interactive interior design app with a furniture catalogue | Built for people clicking, not batch jobs. Not used. |
| **FreeCAD** BIM / Arch workbench (LGPL) | Parametric walls, windows, doors; Python API; IFC export | Heavy runtime for what is an extrusion. Worth revisiting only if BIM (IFC) output becomes a requirement. |
| **IfcOpenShell** (LGPL) | IFC (BIM) read / write | Possible later export format for builders / architects. Not needed for display. |
| **trimesh** (MIT) | Mesh processing, glTF I/O | Used as an **independent reader to validate the GLB** during development (loads it, consistent winding, positive wall volume). Not a runtime dependency. |
| **manifold3d** (Apache-2.0) | Robust mesh booleans | Not needed: openings are already gaps (§1). |
| **pyrender** / **moderngl** / **Open3D** (MIT) | OpenGL rasterisation from Python | Need an OpenGL context: EGL / OSMesa on servers, flaky off-screen on Windows, GPU / driver-dependent output. Rejected for portability and determinism. |
| **three.js** (MIT), **Google `<model-viewer>`** (Apache-2.0), Babylon.js | Web viewers for glTF | **Recommended for the Homish site**: `<model-viewer src="…glb">` gives orbit / zoom / AR with one tag. `tools/render_3d.py` writes a review page with it. |
| **glTF 2.0** (Khronos open standard) | The "JPEG of 3D" | **Chosen model format**: opens in browsers, Blender, Windows 3D Viewer, Unity / Unreal. Written by our own ~200-line writer (no dependency). |
| CubiCasa5k, Raster-to-Vector, HouseDiffusion, other DL floor-plan models | Neural plan parsing / generation | Machine-learning models: **out of scope** (no AI). |

**Rendering choice:** a small **deterministic CPU renderer** (`cv3d/raster.py`, numpy + OpenCV + Pillow) instead
of any of the above. A floor-plan scene is a few thousand triangles, so a numpy z-buffer is fast enough
(~5 s per view at 3200 px supersampled), needs no GPU, and gives identical bytes on every machine, which keeps
the cache and QA rules of the 2D engine valid.

---

## 3. Architecture

```mermaid
flowchart LR
    S[(scene.json<br/>2D engine)] --> B[build.py<br/>scene to 3D model]
    B --> M[Model: nodes per object<br/>walls, openings, floors, slab, furniture]
    M --> G[gltf.py<br/>.glb, full-height walls]
    M --> R[raster.py<br/>CPU renderer, cut walls]
    R --> V1[axo view PNG] & V2[top view PNG]
    V1 & V2 --> C[watermark.compose<br/>info strip + logo]
    C & G --> BU[bundle: images/floorplans_3d/<br/>models/floorplans/]
```

### 3.1 Scene → 3D (`cv3d/build.py`)

World frame = glTF frame: metres, X = plan x, Y up, Z = plan y (seen from above it *is* the 2D plan).

| Element | Rule |
|---|---|
| Walls | every rectangle extruded to `wall_height_ft` (10 ft); charcoal top cap (the 2D wall colour), warm white sides |
| Thin walls | facing a balcony / the outside → glass balustrade with steel top rail (`railing_ft` 3.5 ft); else a thin partition |
| Door gaps | stacked slices merged; band widened to the walls at its jambs; **lintel** from `door_head_ft` (7 ft) to the ceiling if both jambs meet walls (else it's an open side of a room, nothing built); **leaf** open 90° on its hinge into the room it swings into, where the 2D engine found the swing (entrance door darker) |
| Window gaps | classified by probing the room polygons on both sides: balcony↔outside → **railing**; balcony↔room → **sliding door** (no sill); toilet → **ventilator** (sill 4.5 ft); kitchen / utility → sill 3.5 ft; else sill 2.5 ft. Each: sill wall + stone sill board, lintel, aluminium frame + mullion, glass |
| Floors | room polygon (simplified), finish by room type: oak planks along the long side (bedrooms / study), 600 mm tiles (living, dining, foyer, kitchen), 300 mm tiles (toilets, utility), deck boards across the long side (balconies). A region the 2D engine marked outdoor only because a balcony merged into it takes its indoor label's finish |
| Slab | union of rooms (grown into their walls) + walls + openings, 6 in thick: shows at door thresholds and as the model's base |
| Furniture | `cv3d/furniture.py`: one parametric model per 2D icon (27), built in the **same local frame** as `cv/icons.py` (feet, back against the wall at v = 0), placed with the same centre / size / rotation. Heights from catalogue / ergonomic sizes (bed 22-24 in, seat 16-18 in, counter 35 in, wardrobe 7 ft, WC pan 15 in / cistern 30 in) |
| Labels | room label + dimension + room type at the label's 2D position; a typed room with no label read gets a generic name |

The exported model keeps full-height walls; the rendered views use walls cut at `cut_height_ft` (7.5 ft) so
the rooms stay visible (dollhouse cut), with a slice of lintel showing over each door.

### 3.2 CPU renderer (`cv3d/raster.py`)

1. **z-buffer rasterisation** of opaque triangles (back faces culled) at 2× supersampling. The ground plane's
   depth is set in closed form, not rasterised. Barycentrics are computed relative to a vertex, so float32 is exact enough.
2. **Shadow map** from the sun (orthographic), 4-tap PCF. Shadows on the ground around the unit are softened
   (`ground_shadow`).
3. **Ambient occlusion, plane-aware:** each triangle's exact depth gradient predicts where a neighbour on the
   same plane would be, so flat floors seen at a slant get no false darkening. Computed at half resolution.
4. **Shading in linear light:** hemispheric ambient × AO + Lambert sun × shadow. Floor finishes are evaluated
   per pixel from the world position (`patterns.py`); joints thinner than a pixel are drawn at reduced strength,
   so they neither alias nor vanish.
5. **Outlines:** depth Laplacian (a plane's depth is linear on screen, so its Laplacian is zero except at
   silhouettes) plus creases between different flat surfaces.
6. **Glass:** the front-most glass layer is blended over the opaque image.
7. **Resolve:** area downsample in linear light → sRGB; room label cards and the corner badge drawn on top (`labels.py`).

**Labels (`labels.py`).** Each label is a rounded white card with a soft shadow: a colour dot for the room type,
the name in Inter SemiBold, the size underneath in Inter Regular. Builder abbreviations are spelled out
(`MASTER BED RM.` → Master Bedroom, `TOI.` → Toilet, `12'0"X14'0"` → 12'0" × 14'0"). A card sits inside its room as
seen on screen: the room's floor outline minus every wall pixel, at the point nearest the plan's label spot with
enough clearance (small rooms: near their middle), so a label behind a wall moves to the visible part of its room.
Cards that would overlap are nudged apart (large rooms placed first). A "3D VIEW" badge with an "illustrative"
note marks the image as a generated 3D view. The ground fades slightly towards the frame edges, and the view is
framed on the model's real silhouette.

Views: `axo` (azimuth −30°, elevation 58°) and `top` (89.5°). Both are orthographic, which is standard for floor-plan 3D.

### 3.3 glTF (`cv3d/gltf.py`)

One node per object (`walls`, `lintels_sills`, `windows`, `railings`, `doors`, `floor_<room>`, `slab`,
`<icon>_<n>`) under a root `floor_plan` node. Extras carry units, px/ft, the room schedule and label anchors, so a web
viewer can hide walls, highlight a room or list furniture. Materials are PBR metallic-roughness; glass uses
`BLEND`. Floor finishes are **baked repeating PNG textures** generated by the same pattern functions as the
renderer, so the model and the images match. `validate_glb()` checks the structure (chunks, views, accessor sizes,
index range, unit normals). A typical 2-3 BHK model is ~0.5 MB with ~5 k triangles.

---

## 4. Integration

| Where | What |
|---|---|
| `floorplans.py` | after a redraw is bundled (published / needs_check): `_publish_3d` → views composed with the **same info strip + watermark** as the 2D plan → `images/floorplans_3d/<name>_<view>.png`; model → `models/floorplans/<name>.glb`. The scene is kept in `work/floorplans/scenes/<name>.json`. A 3D failure never costs the 2D plan (recorded as `render_3d.status = "error"`, retried next run) |
| cache | manifest entries record `render_3d` (`engine`, `style_version`, refs). Bumping `[floorplans_3d] style_version` rebuilds **only the 3D** from the stored scene (no download, no OCR) |
| `project.json` (record) | `images_2d[].homish.render_3d` = status, views (ref, width, height), model_ref |
| bundle | `floor_plans.plans[].images_3d` (previously always emptied: the portal's own 3D viewers are never kept) now lists Homish's 3D views: `{name, view, url, width, height, alt, caption, model_url, qa_status}`. Manifest counts `views_3d`, `models_3d`; the GLB's content type is `model/gltf-binary` |
| memory | renders take turns (2 at a time) since one holds a few hundred MB of supersampled buffers |
| CLI | `python tools/render_3d.py <scene.json…>` → views, `.glb` and a `<model-viewer>` review page (model embedded, works from `file://`) |

**Homish side (to do there):** the importer must accept `images_3d[].url` (PNG, as for 2D) and upload
`model_url` (`.glb`, `model/gltf-binary`) to ImageKit, or skip it until a viewer exists. Showing it is one tag:
`<model-viewer src="{model_url}" camera-controls ar>`.

---

## 5. Results (25 stored scenes: 16 Prestige Shantiniketan + 9 Prestige Falcon City)

* All 25 build and pass the 3D QA (walls present, every room floored, every fixture modelled, valid GLB).
* 3.2-6.9 k triangles per unit, GLB ≈ 0.4-0.6 MB.
* ≈ 10 s per plan for both views at 1600 px (≈ 5 s per view), on the same CPU the 2D engine takes ≈ 13 s on.

## 6. Limits / next steps

* The 3D model inherits the 2D scene's mistakes (a missed wall stays missed; a merged balcony + living stays one floor).
  Fixing the scene fixes both.
* Rooms whose name the 2D engine did not read stay unlabelled (a room typed from furniture alone gets a generic
  name). A size with no name (ducts, shafts) is not shown in 3D.
* No ceilings, skirting or wall cabinets (they would hide the rooms in a dollhouse view).
* Optional future tiers: Blender/Cycles photoreal renders from the same GLB; IFC export via IfcOpenShell for BIM users.
