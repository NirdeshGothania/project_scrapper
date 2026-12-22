# Homish project scraper

One command takes 99acres project links and produces **upload bundles** for Homish
(Admin → Manage Apartment Projects → Import). For each project it runs:

1. **Scrape**: Selenium plus the page's own JSON endpoints. Registry tables are OCR'd from their PNG pages.
2. **Floor plans**: a local OpenCV redraw with the Homish info strip and watermark. There are no API calls.
3. **Description**: rewritten with Vertex AI (Gemini). This is the only Google Cloud call, and it is optional.
4. **Bundle**: downloads the exterior and amenity photos, the logos and the brochure, and writes `project.json` and `manifest.json` (plus a zip).

Several projects run at the same time, one headless Chrome each.

## Run locally (Windows PowerShell)

### 1. One-time setup on each machine

You need Python 3.11+ and Google Chrome. Selenium downloads the matching chromedriver by itself.

```powershell
cd F:\homish_web\project_scrapper
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

### 2. Google Cloud key

Save the file `homish-515119-sa.json` in the `credentials` folder, as `credentials\homish-515119-sa.json`.

### 3. Your links file

Each person scrapes their own CSV from `project_links\batches\`:

| Person | Links file | Links |
|---|---|---|
| Tosif | `project_links\batches\bengaluru_tosif.csv` | 102 |
| Deepak | `project_links\batches\bengaluru_deepak.csv` | 102 |
| Meenal | `project_links\batches\bengaluru_meenal.csv` | 102 |
| Kapil | `project_links\batches\bengaluru_kapil.csv` | 102 |
| Nirdesh | `project_links\batches\bengaluru_nirdesh.csv` | 101 |
| Sathvika | `project_links\batches\bengaluru_sathvika.csv` | 101 |
| Ali | `project_links\batches\bengaluru_ali.csv` | 101 |

### 4. Scrape + redraw floor plans + bundle

Use your own file. For example, Tosif runs:

```powershell
python scraper_99acres.py --csv project_links\batches\bengaluru_tosif.csv --workers 3
```

* Everyone can write to the same `output\` folder, because project folder names never collide.
* **Each project is saved the moment it finishes:** its bundle, `output\final_output\<key>.zip` and a
  `work\done.json` marker. The run report `output\runs\run-<time>.json` is rewritten after every project.
  A crash, a closed terminal or Ctrl+C loses only the projects that were still in progress.
* **Resume:** run the same command again. Finished projects are skipped. A project interrupted after its
  scrape continues from the saved scrape, without opening the browser. Only unfinished projects are
  processed. Use `--redo` to process every link again. `--force` and `--retry-checks` also process
  everything again.
* All 7 files one after another on one machine (safe to re-run; finished projects are skipped):
  ```powershell
  foreach ($n in "tosif","deepak","meenal","kapil","nirdesh","sathvika","ali") { python scraper_99acres.py --csv "project_links\batches\bengaluru_$n.csv" --workers 3 }
  ```
* `--csv` can be repeated, and it also accepts a plain `.txt` file with one link per line. Single links
  also work: `python scraper_99acres.py URL1 URL2`.

### 5. Regenerate floor plans only (no browser) for your file

Use this after a change to the floor-plan engine or to `enrich.config.toml`. It only covers projects
already scraped into `output\`. Links not scraped yet are listed and skipped.

```powershell
python enrich.py --csv project_links\batches\bengaluru_tosif.csv --dry-run         # what would run
python enrich.py --csv project_links\batches\bengaluru_tosif.csv                   # cached plans are kept
python enrich.py --csv project_links\batches\bengaluru_tosif.csv --retry-checks    # redraw needs_check plans
python enrich.py --csv project_links\batches\bengaluru_tosif.csv --force           # redraw everything
```

### 6. Results

* `output\final_output\<key>.zip`: one upload zip per project, all in one folder.
* `output\runs\run-<time>.json`: the status of every project in a run. Failed projects are listed
  with their error at the end of each run.

### 7. Other options

```bash
python scraper_99acres.py URL --no-description            # no Google Cloud call at all
python scraper_99acres.py URL --reuse-scrape              # rebuild from the last scrape (no browser)
python scraper_99acres.py URL --show-browser              # visible Chrome, for debugging
python enrich.py output/<key>                             # re-run one project already scraped
python enrich.py --check                                  # test the Google Cloud setup
```

### 8. Split the master CSV into the 7 links files

The files in `project_links\batches\` already exist. Re-run this only when the master CSV changes:

```powershell
python tools\split_links.py project_links\bengaluru_homish_project_links.csv --names "Tosif,Deepak,Meenal,Kapil,Nirdesh,Sathvika,Ali"
```

It writes one file per name, `project_links\batches\bengaluru_<name>.csv`, and the files differ in size
by at most one link. Links that are not project pages (resale, rent, builder or listing pages) cannot be
scraped. They go to `bengaluru_skipped.csv` instead.

## Output

```
output/<key>/                       key = project part of the link, e.g. prestige-shantiniketan-whitefield-bangalore-east-r4172
  bundle/                           ← upload this folder on Homish …
    manifest.json                   format "homish-project-bundle" v1, counts, file list (size + sha256)
    project.json                    the project; files are referenced as "bundle:<path>"
    images/gallery/exterior/        exterior photos  (the only two gallery categories Homish shows)
    images/gallery/amenity/         amenity photos
    images/floorplans/              Homish redraws (PNG, info strip + watermark)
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
similar projects, articles, sellers, 3D viewer links, videos, interior photos and master/location plans.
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
