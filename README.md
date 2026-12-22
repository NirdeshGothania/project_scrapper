# Homish project scraper

One command takes 99acres project links and produces **upload bundles** for Homish
(Admin → Manage Apartment Projects → Import). For each project it runs:

1. **Scrape**: Selenium plus the page's own JSON endpoints. Registry tables are OCR'd from their PNG pages.
2. **Floor plans**: a local OpenCV redraw with the Homish info strip and watermark, plus **3D views and a
   glTF model** extruded from the redraw (`PLAN_3d_floorplan.md`). There are no API calls.
3. **Description**: rewritten with Vertex AI (Gemini). This is the only Google Cloud call, and it is optional.
4. **Bundle**: downloads the exterior and amenity photos, the logos and the brochure, and writes `project.json` and `manifest.json` (plus a zip).

Several projects run at the same time, one headless Chrome each.

```bash
pip install -r requirements.txt
python scraper_99acres.py "https://www.99acres.com/prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172"
python scraper_99acres.py URL1 URL2 URL3 --workers 3      # three projects in parallel
python scraper_99acres.py --urls-file links.txt           # one link per line, # comments allowed
python scraper_99acres.py URL --no-description            # no Google Cloud call at all
python scraper_99acres.py URL --reuse-scrape              # rebuild from the last scrape (no browser)
python enrich.py output/<key>                             # same, for projects already scraped
python enrich.py --check                                  # test the Vertex AI setup
```

## Output

```
output/<key>/                       key = project part of the link, e.g. prestige-shantiniketan-whitefield-bangalore-east-r4172
  bundle/                           ← upload this folder on Homish …
    manifest.json                   format "homish-project-bundle" v1, counts, file list (size + sha256)
    project.json                    the project; files are referenced as "bundle:<path>"
    images/gallery/exterior/        exterior photos  (the only two gallery categories Homish shows)
    images/gallery/amenity/         amenity photos
    images/floorplans/              Homish redraws (PNG, info strip + watermark)
    images/floorplans_3d/           3D views of the redraws (axonometric + top, PNG, same strip + watermark)
    models/floorplans/              3D models of the redraws (glTF 2.0 .glb, for <model-viewer> / three.js)
    images/logos/                   project and developer logos
    documents/brochure-….pdf        builder brochure
  work/                             caches for the next run: raw API payloads, registry pages,
                                    floor-plan originals, enrich_manifest.json, project.scraped.json,
                                    project.enriched.json, debug overlays (--debug)
output/final_output/<key>.zip       … or upload this zip (same files); the zips of all projects are collected here
output/runs/run-<time>.json         status + counts of every project in a run
```

The bundle contains **no links to 99acres** (`meta.url` stays as the source reference, which
Homish uses to spot duplicates and never shows). It also leaves out third-party listings, reviews,
similar projects, articles, sellers, the portal's 3D viewer links, videos, interior photos and master/location
plans. Its `images_3d` are Homish's own 3D renders of the redraws.

To rebuild 3D outputs from a stored scene (no detection): `python tools/render_3d.py <scene.json>`; it also
writes a `*_viewer.html` to orbit the model in a browser.
Registry images are only used as OCR input and stay in `work/`.

On import, Homish uploads every bundle file to ImageKit under `/projects/<slug>/…` with stable
names. Importing the same bundle again (or a newer one into an existing project) therefore reuses
the same files and does not create duplicates.

## Floor-plan statuses

| status | in the bundle | meaning |
|---|---|---|
| `published` | yes | the redraw passed every automatic check |
| `needs_check` | yes, flagged | walls and rooms were found, but a check failed (unclear text, or the drawing disagrees with the listing). Homish lists these plans in the import summary so the admin can preview them and keep, replace or remove each one |
| `unusable` | no | no walls or rooms were found |
| `error` | no | download or engine failure; retried on the next run |

There is no review folder. Use `--retry-checks` to redraw flagged plans after a change to the
engine, and `--debug` to write stage overlays to `work/debug/`.

## Tests

```bash
python -m unittest discover -s tests
```
