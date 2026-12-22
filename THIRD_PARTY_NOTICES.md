# Third-party material

| What | Where | From | Licence |
|---|---|---|---|
| Inter font (Regular, SemiBold, Bold) | `assets/fonts/Inter-*.ttf`, licence `assets/fonts/OFL.txt` | The Inter Project Authors (github.com/rsms/inter), copied from the ArtCraft team's [storytold/craft-fonts](https://github.com/storytold/craft-fonts) (`fonts/inter/`) | SIL Open Font License 1.1 |
| Hatch pattern definitions ANSI31, ANSI37, LINE, NET, SQUARE, BRICK, DOTS (angles, offsets, dash values) | `homish_enrich/cv/hatch.py` | [storytold/cadcraft](https://github.com/storytold/cadcraft) `crates/doc/src/library.rs` | MIT OR Apache-2.0 |

| `<model-viewer>` web component 3.5.0 (not bundled; the generated `*_viewer.html` loads it from cdn.jsdelivr.net) | `homish_enrich/cv3d/viewer.py` | Google ([google/model-viewer](https://github.com/google/model-viewer)) | Apache-2.0 |

The 3D engine (`homish_enrich/cv3d/`) copies no third-party code: the mesh builder, glTF 2.0 writer and
CPU renderer are written here on numpy, shapely and Pillow. trimesh was used only outside the repo to check
the GLB files. See `PLAN_3d_floorplan.md` for the tools that were surveyed.

## Ideas used, no code copied

The OpenCV engine (`homish_enrich/cv/`) re-implements in Python, from their published descriptions, ideas
found in the ArtCraft team's open-source Crafting Apps (Apache-2.0 / MIT):

- **VectorCraft Image Trace** ([storytold/vectorcraft](https://github.com/storytold/vectorcraft) `crates/trace`):
  JPEG 8 x 8 block-grid detection and ramp smoothing of small block steps (`trace/src/deblock.rs`,
  after ITU-T H.263 Annex J) -> `normalise.deblock`; edge position from anti-aliased coverage
  (`trace/src/subpixel.rs`) -> `walls.refine_subpixel`.
- **CADCraft** ([storytold/cadcraft](https://github.com/storytold/cadcraft)): PAT hatch semantics
  (`hatch.py`); AIA layer names, three-line window glazing and door leaf + arc of its sample apartment
  (`crates/engine/src/sample.rs`, `examples/apartment.dxf`) -> `dxf.py`; the room schedule.

ArtCraft itself ([storytold/artcraft](https://github.com/storytold/artcraft)) is a generative-AI image and
video studio; it is not used (the floor-plan engine uses no generative AI).

## Builder symbol templates

`assets/cv_profiles/templates/prestige/*.png` are small crops of the builder's own drawing symbols (WC,
basin, hob, sink, chair, dining set, bed, side table) cut from Prestige floor plans (Shantiniketan, Falcon
City) as hosted on 99acres. They are used only
as matching references to locate the same symbols on other plans; they are never published or drawn into a
Homish image. See decision D1 in `PLAN_vertex_enrichment.md` on the rights question for source plans.
