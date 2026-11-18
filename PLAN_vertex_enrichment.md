# Homish Enrichment Pipeline: Plan & Implementation Plan

**Scope:** add an *enrichment* step after the 99acres scraper that

1. regenerates every **2D floor plan image** with Vertex AI (Gemini image model),
2. stamps the **Homish watermark** (`assets/homish_logo.png`) on each image,
3. uploads the result to Google Cloud Storage and writes the **new image links** into the project JSON,
4. rewrites `overview.description` with **Gemini 3.8 Flash**.

**Status:** plan only. Nothing in this document is implemented yet.

---

## 0. Decisions to confirm before building

| # | Decision | Recommendation |
|---|----------|----------------|
| D1 | **Rights to floor-plan images.** The 2D plans are the builder's material, hosted by 99acres. Redrawing them and replacing their watermark with ours can raise copyright and 99acres Terms-of-Use issues. | Get a legal opinion. Prefer builder-supplied plans or a builder partnership where possible. The pipeline stores the source URL per image so provenance is always traceable. |
| D2 | **AI fidelity.** Image models can silently change wall positions, room labels or dimensions. A wrong floor plan misleads buyers. | Run an automated check on every image (§4.4). An image that fails is **not published** and goes to a human review queue. |
| D3 | **Image model.** | `gemini-3-pro-image` (best quality for detailed edits and on-image text such as `12'0" x 10'0"`). Use `gemini-3.1-flash-image` as the cheaper option. Make it a config value. |
| D4 | **How links are served.** ✅ **Decided: public URLs.** | A public-read GCS bucket (`gs://homish-media`) with permanent links like `https://storage.googleapis.com/homish-media/projects/{project_id}/floorplans/{plan_id}_{sha8}.png` (later behind Cloud CDN on `media.homish.in`). Signed URLs were rejected because they expire after at most 7 days. Only floor-plan images go in this bucket; nothing private. |
| D5 | **Original spec said "Homish-drawn SVG" (§4.5).** | This plan produces raster PNGs. Vector SVG would need a separate approach (vision model → room-geometry JSON → our own SVG renderer). Listed as a possible later phase. |

---

## 1. Where it fits

```mermaid
flowchart LR
    A[scraper_99acres.py] -->|output/&lt;slug&gt;/project.json| B[enrich.py]
    B --> C[Floor-plan stage]
    B --> D[Description stage]
    C --> C0[plan details + parsed unit_spec<br/>= plan_context] --> C1[download 2D plan] --> C2[Gemini image model<br/>regenerate with plan_context] --> C3[QA check<br/>OCR + vision + plan details] --> C4[Pillow info strip<br/>+ watermark] --> C5[upload to GCS]
    D --> D1[facts from project.json] --> D2[gemini-3.8-flash<br/>structured output] --> D3[fact check]
    C5 --> E[output/&lt;slug&gt;/project.homish.json]
    D3 --> E
```

Enrichment is a **separate command**, not part of the scraper:

- Scraping is cheap and repeatable. Enrichment costs money and should only run on new or changed data.
- `project.json` stays the untouched source record. Enriched data goes to `project.homish.json`.
- A manifest makes reruns idempotent, so unchanged images are never regenerated (§4.6).

---

## 2. GCP setup (step by step)

Do this once with the account **contact@homish.in** on project **Homish** (`homish-515119`, number `586298363463`).

### 2.1 Install and log in

1. Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install (Windows installer).
2. Log in and select the project:
   ```powershell
   gcloud auth login contact@homish.in
   gcloud config set project homish-515119
   ```
3. Set up Application Default Credentials. The Python SDKs use these automatically, so no key files are needed:
   ```powershell
   gcloud auth application-default login
   gcloud auth application-default set-quota-project homish-515119
   ```

### 2.2 Billing

4. Console → **Billing** → confirm a billing account is linked to `homish-515119`. Vertex AI won't work without billing.
5. Console → **Billing → Budgets & alerts** → create a budget (for example ₹5,000/month) with alerts at 50/90/100%. This guards against a runaway batch.

### 2.3 Enable APIs

6. Enable the APIs:
   ```powershell
   gcloud services enable aiplatform.googleapis.com storage.googleapis.com iamcredentials.googleapis.com
   ```

### 2.4 Check model access

7. Console → **Vertex AI → Model Garden**. Search for `gemini-3.8-flash` and `gemini-3-pro-image` (or `gemini-3.1-flash-image`) and open each model card. Accept any terms shown. Note which **regions** each model supports. Newer Gemini models are often available only on the `global` endpoint, which is the plan's default (`GCP_LOCATION=global`).
8. Console → **IAM & Admin → Quotas**, filter by "Vertex AI" and the model names. Check requests-per-minute for both models. Request an increase if batch runs hit 429 errors.

### 2.5 Storage bucket for the regenerated images

9. Create the bucket (Mumbai region, close to Indian users):
   ```powershell
   gcloud storage buckets create gs://homish-media --location=asia-south1 --uniform-bucket-level-access
   ```
10. Make the bucket publicly readable. Only objects in it are exposed; nothing else in the project.
    ```powershell
    gcloud storage buckets add-iam-policy-binding gs://homish-media --member=allUsers --role=roles/storage.objectViewer
    ```
    If this fails with *"public access prevention"*, an org policy is blocking public buckets. Either ask the org admin to relax `storage.publicAccessPrevention` for this bucket, or serve via Cloud CDN + load balancer (D4).
11. Optional, for later: put Cloud CDN and a custom domain (`media.homish.in`) in front of the bucket.

### 2.6 Service account (for servers and scheduled runs)

On a laptop, ADC from step 3 is enough. For a VM, Cloud Run job or CI, create a dedicated identity:

12. Create the service account:
    ```powershell
    gcloud iam service-accounts create homish-enricher --display-name="Homish enrichment pipeline"
    ```
13. Grant only what's needed:
    ```powershell
    gcloud projects add-iam-policy-binding homish-515119 --member="serviceAccount:homish-enricher@homish-515119.iam.gserviceaccount.com" --role="roles/aiplatform.user"
    gcloud storage buckets add-iam-policy-binding gs://homish-media --member="serviceAccount:homish-enricher@homish-515119.iam.gserviceaccount.com" --role="roles/storage.objectAdmin"
    ```
14. Attach the service account to the Cloud Run job or VM. **Avoid JSON key files.** If one is unavoidable, store it outside the repo and add it to `.gitignore`.

### 2.7 Smoke test (after setup)

15. Check that everything is reachable:
    ```powershell
    pip install google-genai google-cloud-storage
    python -c "from google import genai; c=genai.Client(vertexai=True, project='homish-515119', location='global'); print(c.models.generate_content(model='gemini-3.8-flash', contents='Say OK').text)"
    gcloud storage ls gs://homish-media
    ```

---

## 3. Configuration

New file `enrich.config.toml` (committed; contains no secrets):

```toml
[gcp]
project_id = "homish-515119"
location   = "global"            # Vertex endpoint for Gemini models
bucket     = "homish-media"
public_base_url = "https://storage.googleapis.com/homish-media"   # later: https://media.homish.in

[models]
image_model = "gemini-3-pro-image"      # alt: gemini-3.1-flash-image
text_model  = "gemini-3.8-flash"        # description + QA vision check

[floorplans]
prompt_version  = "fp-v1"
max_attempts    = 3
concurrency     = 4
output_format   = "png"
max_long_edge   = 2048
info_strip      = true       # print unit details (from plan_context) under the plan
info_strip_font = "assets/fonts/Inter-SemiBold.ttf"
include_status_in_strip = false

[watermark]
logo_path       = "assets/homish_logo.png"
corner_width_pct  = 0.18     # bottom-right logo width relative to image width
corner_opacity    = 0.85
center_width_pct  = 0.45     # faint centred mark that is hard to crop out
center_opacity    = 0.08
margin_pct        = 0.03

[description]
prompt_version  = "desc-v1"
temperature     = 0.4
max_words       = 180
```

---

## 4. Floor-plan stage: design

### 4.1 Input

From `project.json`, `floor_plans.plans[*].images_2d[*]`:

```json
{"name": "3BHK (8), Super Area : 1757 sqft (163.23 sqm), Apartment",
 "alt": "3 BHK Flat in Prestige Shantiniketan floor plan 1,757 sqft (163.23 sqm)",
 "url": "https://newprojects.99acres.com/projects/prestige/prestige_shantiniketan/maps/reo6dzg6.jpg"}
```

Prestige Shantiniketan has 16 plans with one 2D image each, so 16 generations (plus retries). 3D images are **out of scope** and passed through unchanged.

### 4.1a Plan details sent with each image

Every image sits inside a plan entry (`floor_plans.plans[*]`) that already carries structured details. Those details go **with the image** into regeneration, QA, the info strip and the alt text, so the model redraws a known unit instead of guessing.

Example plan entry (from the current `project.json`):

```json
{"id": "5a46710382db27140dfc8243", "config": "2 BHK Apartment", "bhk": "2 BHK", "bedrooms": 2,
 "property_type": "Apartment", "area_type": "Super Built-up Area", "area_sqft": 1165.0,
 "area_label": "1165 sq.ft.", "area_secondary_label": "108.23 sq.m.",
 "price_label": "2.55 Cr", "price_note": "+ Charges", "price_per_sqft": 21888,
 "construction_status": "Ready To Move",
 "images_2d": [{"name": "2BHK+2T (9), Super Area : 1165 sqft (108.23 sqm), Apartment", "...": "..."}]}
```

**Room spec parsed from the image `name`.** A new `parse_unit_name()` turns the 99acres naming pattern into a structured unit spec:

| `images_2d[].name` | Parsed `unit_spec` |
|---|---|
| `2BHK+2T (9), Super Area : 1165 sqft (108.23 sqm), Apartment` | `{bedrooms: 2, toilets: 2, extras: [], variant: "9"}` |
| `3BHK+4T+Study+Servant Room (12), Super Area : 2171 sqft …` | `{bedrooms: 3, toilets: 4, extras: ["Study", "Servant Room"], variant: "12"}` |
| `4BHK (16), Super Area : 2912 sqft (270.53 sqm), Apartment` | `{bedrooms: 4, toilets: null, extras: [], variant: "16"}` |

Rules: `(\d+)\s*BHK` → bedrooms, `\+(\d+)T` → toilets, every other `+Token` → extras, `\((\w+)\)` → variant number. The area in the name must match `plans[].area_sqft` (sanity check). `bedrooms` falls back to `plans[].bedrooms` when the name has no BHK token.

**How each field is used**

| Field (from `plans[*]` + project) | Prompt context | QA check | Info strip on image | Alt text / filename |
|---|:-:|:-:|:-:|:-:|
| `bhk`, `bedrooms`, `property_type` | ✅ | ✅ bedroom count must match | ✅ | ✅ |
| `unit_spec.toilets`, `unit_spec.extras` (Study, Servant Room…) | ✅ | ✅ toilet count / extras must be present | ✅ | ✅ |
| `area_label`, `area_secondary_label`, `area_type` | ✅ (so the model doesn't invent a different total) | ✅ no conflicting total-area text on the plan | ✅ | ✅ |
| `unit_spec.variant` | — | — | ✅ ("Type 12") | ✅ |
| project `hero.project_name`, `hero.locality` | ✅ | — | ✅ | ✅ |
| `construction_status` | — | — | optional | — |
| `price_label`, `price_inr`, `price_per_sqft` | ❌ | ❌ | ❌ **never drawn**: prices change; a baked-in price goes stale | ❌ (stays in JSON only) |
| `sellers` | ❌ | ❌ | ❌ | ❌ (third-party names, never on Homish images) |

Each image's details are bundled into one `plan_context` object, used everywhere below:

```json
{"project": "Prestige Shantiniketan", "locality": "Whitefield, Bangalore",
 "config": "3 BHK Apartment", "bedrooms": 3, "toilets": 4, "extras": ["Study", "Servant Room"],
 "variant": "12", "area_label": "2171 sq.ft.", "area_secondary_label": "201.69 sq.m.",
 "area_type": "Super Built-up Area", "property_type": "Apartment"}
```

### 4.2 Steps per image

1. **Download** the `ORIGINAL` variant with `requests`, using a browser User-Agent, a timeout and 3 retries. Compute `sha256` of the bytes. That hash is the cache key.
2. **Cache check**: if the manifest has `{sha256, prompt_version, image_model}` with status `published`, reuse its URL and skip the image.
3. **Build `plan_context`** from the plan entry and the parsed `unit_spec` (§4.1a).
4. **Regenerate** with the Gemini image model (`google-genai`, `vertexai=True`):
   - inputs: the original image + the prompt below with `plan_context` filled in.
   - `response_modalities=["IMAGE"]`, low temperature, same aspect ratio as the source.
5. **QA check** (§4.4) against both the original image and `plan_context`. On failure, retry with the issues added to the prompt, up to `max_attempts`.
6. **Info strip + watermark** with Pillow, not the AI (§4.5). The strip prints unit details from `plan_context`; the watermark is the Homish logo. Done in code so the text and mark are exact on every image.
7. **Upload** to `gs://homish-media/projects/{project_id}/floorplans/{slug}_{sha8}.png`, where `slug` comes from `plan_context` (e.g. `3bhk-4t-study-servant-room-2171sqft-type12`). Set `Cache-Control: public, max-age=31536000, immutable` and content type `image/png`. The hash in the name means a changed source gets a new URL, so CDNs never serve a stale image.
8. **Record** the result in the manifest and in `project.homish.json`, together with `plan_context` and a new Homish alt text (§6).

### 4.3 Regeneration prompt (v1)

```
You are redrawing a residential apartment floor plan for the Homish property platform.

Redraw the attached floor plan as a clean, modern 2D architectural floor plan.

MUST PRESERVE EXACTLY:
- every wall, door, window and opening, in the same position and proportion
- every room and its label (e.g. "BEDROOM", "KITCHEN", "TOILET", "BALCONY")
- every dimension text exactly as written (e.g. 12'0" x 10'0")
- the orientation / north arrow if present

MUST REMOVE:
- all logos, watermarks, website names, phone numbers and builder branding
- photographic texture, noise, scanning artefacts

STYLE:
- pure white background, dark charcoal walls (#2B2B2B), thin consistent line weights
- room fills in very light neutral tints; accent colour #12B981 only for door swings
- clean sans-serif labels, horizontally aligned, legible at small sizes
- no furniture unless it is present in the original; no 3D, no perspective, no shadows

Do not invent rooms, dimensions or text. If something is unreadable, leave it out rather than guess.
Do not add any title, area, price or caption text. Homish adds the unit details separately.

UNIT DETAILS (use these to read the plan correctly; they describe this exact unit):
- Project: {project}, {locality}
- Configuration: {config}, variant/type {variant}
- Bedrooms: {bedrooms}
- Toilets: {toilets_or_unknown}
- Additional rooms: {extras_or_none}        e.g. Study, Servant Room
- Total area: {area_label} ({area_secondary_label}), {area_type}

The redrawn plan must show exactly {bedrooms} bedrooms{toilets_clause}{extras_clause}.
If the original appears to differ from these details, follow the ORIGINAL drawing and do not add or remove rooms.
```

`{toilets_clause}` → `", {toilets} toilets"` when known; `{extras_clause}` → `", plus a Study and a Servant Room"` etc. Leaving a clause out when the value is unknown keeps the model from being pushed toward a wrong count.

The last line is deliberate: the details guide the model's *reading* of the drawing, but the drawing stays the source of truth. A disagreement between the details and the drawing is reported by QA (§4.4); the model isn't asked to "fix" it.

### 4.4 Automated QA (decides whether an image is published)

Three checks. All must pass.

1. **Text check (deterministic, free)**: run RapidOCR (already a dependency for registry rows) on the original and the regenerated image. Extract room labels and dimension strings (`\d+'\s*\d*"?\s*[xX×]\s*\d+'`). Pass if ≥ 90% of the original's dimension strings and room labels appear in the regenerated image, and **no new** dimension strings appear.
2. **Vision check (Gemini 3.8 Flash)**: send both images **plus `plan_context`** and ask for structured JSON:
   ```json
   {"same_layout": true,
    "room_count_original": 9, "room_count_new": 9,
    "bedrooms_new": 3, "toilets_new": 4, "extras_found": ["Study", "Servant Room"],
    "missing_or_changed": [], "has_foreign_branding": false, "has_added_text": false,
    "verdict": "pass"}
   ```
   Pass when `verdict == "pass"`, the room counts are equal, `has_foreign_branding == false` and `has_added_text == false` (no title/area/price text added by the model).
3. **Plan-details check (deterministic, uses `plan_context`)**:
   - `bedrooms_new == plan_context.bedrooms`
   - `toilets_new == plan_context.toilets` (skipped when the name gave no toilet count)
   - every item in `plan_context.extras` is in `extras_found`
   - any total-area text OCR'd from the new image must match `area_sqft` within 1%

**When the details and the original drawing disagree.** If the *original* image also fails check 3 (the vision call reports its bedroom/toilet count too), the 99acres label is wrong, not the redraw. In that case the image is marked `needs_review` with reason `source_details_mismatch`, so a person decides which to trust. The redraw is never "corrected" to match the label automatically.

On final failure: `status = "needs_review"` with a `reasons` list, `homish_url = null`, and both images are saved locally to `output/<slug>/review/` for a person to approve or reject. **Never publish the 99acres original with our logo on it.**

### 4.5 Info strip + watermark (Pillow)

**Info strip.** The canvas is extended by a white band (about 10% of image height) under the plan. It is drawn by code from `plan_context`, never by the AI, so the text is always exact:

```
┌──────────────────────────────────────────────────────────────────────┐
│                         (regenerated plan)                           │
├──────────────────────────────────────────────────────────────────────┤
│ 3 BHK + Study + Servant Room · 4 Toilets            Type 12          │
│ 2,171 sq.ft (201.69 sq.m) · Super Built-up Area                      │
│ Prestige Shantiniketan, Whitefield, Bangalore           [homish logo]│
└──────────────────────────────────────────────────────────────────────┘
```

- Line 1: `{bedrooms} BHK` + extras + `· {toilets} Toilets` (omitted if unknown), `Type {variant}` right-aligned.
- Line 2: area with thousands separator + secondary unit + area type.
- Line 3: project and locality.
- **No price**, no seller names, no 99acres references.
- Font: a bundled open-licence sans (e.g. Inter / Noto Sans in `assets/fonts/`) so output looks the same on every machine. Colours: charcoal text `#2B2B2B`, Homish green `#12B981` for line 1.
- Can be turned off with `[floorplans] info_strip = false`, e.g. if the website shows the same details as HTML next to the image.

**Watermark.**

- Load `assets/homish_logo.png`. It is already an RGBA PNG with a transparent background.
- **Corner mark**: scale to `corner_width_pct` of the image width, place bottom-right with `margin_pct` (inside the info strip when the strip is on), opacity `corner_opacity`.
- **Centre mark**: scale to `center_width_pct`, centre it, opacity `center_opacity` (about 8%). Faint enough not to hide the plan, and hard to crop out.
- Output as PNG, long edge capped at `max_long_edge`.

### 4.6 Manifest (idempotency, cost control)

`output/<slug>/enrich_manifest.json`:

```json
{"fp:5a46720582db27140dfe4ba0:reo6dzg6": {
   "source_url": "...reo6dzg6.jpg", "source_sha256": "…", "prompt_version": "fp-v1",
   "image_model": "gemini-3-pro-image", "attempts": 1, "qa": {"ocr_match": 0.97, "vision": "pass"},
   "status": "published", "gcs_uri": "gs://homish-media/projects/4172/floorplans/…png",
   "homish_url": "https://storage.googleapis.com/homish-media/projects/4172/floorplans/…png",
   "created_at": "2026-11-19T10:00:00Z"}}
```

A rerun skips every entry already `published` with the same hash, prompt version and model. Changing `prompt_version` deliberately triggers regeneration.

---

## 5. Description stage: design

### 5.1 Input facts (only these may be used)

Built from `project.json`: name, builder, locality/city, status + possession, units, towers, floors, project area, open-area %, configurations with area and price ranges, top amenities (premium first), up to 6 nearest places with distances, the original `overview.description` (as reference only), community rating and positive tags.

### 5.2 Call

- Model `gemini-3.8-flash`, temperature 0.4, `response_mime_type="application/json"` with a `response_schema`:
  ```json
  {"description": "string (120–180 words)",
   "short_description": "string (≤ 160 chars, for cards/meta tags)",
   "highlights": ["string", "… up to 5"]}
  ```
- System instructions: Homish voice (clear, factual, helpful, no hype); Indian English; use **only** the supplied facts; no prices unless supplied; never mention 99acres or other portals, phone numbers or URLs; no superlatives that the facts don't support; don't copy sentences from the original description.

### 5.3 Fact check (before accepting)

- Every number in the output (units, acres, %, sqft, distances, ₹) must appear in the facts JSON. Otherwise retry once with the offending numbers listed, then mark `needs_review`.
- Banned-term filter: `99acres`, `magicbricks`, `housing.com`, phone/URL patterns.
- Length bounds enforced.

### 5.4 Output

`overview.description` is **replaced** with the generated text. The original is kept for audit:

```json
"overview": {
  "description": "Prestige Shantiniketan is a ready-to-move township in Whitefield…",
  "short_description": "…",
  "highlights": ["105-acre township", "…"],
  "description_source": {"text": "<original 99acres text>", "origin": "99acres"},
  "description_meta": {"model": "gemini-3.8-flash", "prompt_version": "desc-v1",
                       "generated_at": "2026-11-19T10:00:00Z", "fact_check": "pass"}
}
```

---

## 6. Output schema changes (`project.homish.json`)

Each plan entry gains a `unit_spec`, and each `images_2d[*]` item gains Homish fields. The source fields stay for provenance:

```json
{
  "id": "5a46720582db27140dfe4b9c",
  "config": "3 BHK Apartment", "bhk": "3 BHK", "bedrooms": 3,
  "area_sqft": 2171.0, "area_label": "2171 sq.ft.", "area_secondary_label": "201.69 sq.m.",
  "area_type": "Super Built-up Area", "price_label": "4.2 Cr", "...": "other existing fields unchanged",
  "unit_spec": {"bedrooms": 3, "toilets": 4, "extras": ["Study", "Servant Room"], "variant": "12",
                "label": "3 BHK + Study + Servant Room · 4 Toilets"},
  "images_2d": [{
    "name": "3BHK+4T+Study+Servant Room (12), Super Area : 2171 sqft (201.69 sqm), Apartment",
    "alt": "3BHK+4T+Study+Servant Room floor plan …",
    "url": "https://newprojects.99acres.com/.../xxxx.jpg",
    "homish": {
      "status": "published",
      "url": "https://storage.googleapis.com/homish-media/projects/4172/floorplans/3bhk-4t-study-servant-room-2171sqft-type12_9f3c1a2b.png",
      "alt": "3 BHK + Study + Servant Room floor plan, 4 toilets, 2,171 sq.ft super built-up, Prestige Shantiniketan, Whitefield",
      "caption": "3 BHK + Study + Servant Room · 4 Toilets · 2,171 sq.ft",
      "width": 2048, "height": 1720,
      "info_strip": true,
      "model": "gemini-3-pro-image", "prompt_version": "fp-v1",
      "qa": {"ocr_match": 0.97, "vision": "pass", "plan_details": "pass",
             "bedrooms": 3, "toilets": 4, "extras_found": ["Study", "Servant Room"]},
      "reasons": []
    }
  }]
}
```

`homish.alt` and `homish.caption` are built from `plan_context` (no AI), so they always match the unit details.

`meta.enrichment` gets a summary: counts of published / needs_review / skipped images, description status, models used, run time.

---

## 7. Code structure

```
project_scrapper/
├── scraper_99acres.py            (unchanged)
├── registry_ocr.py               (unchanged; OCR engine reused by the QA check)
├── enrich.py                     NEW – CLI entry point
├── enrich.config.toml            NEW – settings (§3)
├── assets/
│   ├── homish_logo.png           ADDED – watermark source (transparent RGBA, 1600×626)
│   └── fonts/Inter-SemiBold.ttf  NEW – open-licence font for the info strip
└── homish_enrich/                NEW package
    ├── __init__.py
    ├── config.py                 load + validate TOML, env-var overrides
    ├── gcp.py                    genai.Client(vertexai=True, …) + storage.Client, retries/backoff on 429/5xx
    ├── manifest.py               read/write enrich_manifest.json, cache keys
    ├── plan_context.py           parse_unit_name() + build plan_context, alt text, caption, slug
    ├── floorplans.py             context → download → regenerate → QA → strip/watermark → upload orchestration
    ├── qa.py                     OCR text check + Gemini vision check + plan-details check
    ├── watermark.py              Pillow info strip + logo compositing (pure function: bytes in, bytes out)
    ├── storage.py                GCS upload, object naming, public URL building
    └── description.py            facts builder, prompt, schema, fact check
```

CLI:

```powershell
python enrich.py output/<slug>/project.json                 # both stages
python enrich.py output/<slug>/project.json --only floorplans
python enrich.py output/<slug>/project.json --only description
python enrich.py output/*/project.json --dry-run            # counts + estimated calls, no API spend
python enrich.py output/<slug>/project.json --force         # ignore manifest cache
```

New dependencies: `google-genai`, `google-cloud-storage`, `requests`, `tomli` (only on Python < 3.11; 3.11 has `tomllib`).

---

## 8. Implementation phases

| Phase | Work | Done when |
|-------|------|-----------|
| **P0 GCP setup** | §2 steps 1–15 | Smoke test (step 15) prints `OK` and `gcloud storage ls` works |
| **P1 Skeleton** | `config.py`, `gcp.py`, `manifest.py`, `enrich.py` with `--dry-run` | Dry run lists 16 images + 1 description for Prestige Shantiniketan |
| **P2 Plan context + watermark** | `plan_context.py` (name parser, alt/caption/slug), `watermark.py` (info strip + logo) | All 16 Prestige Shantiniketan names parse (bedrooms, toilets, extras, variant); strip text matches the JSON; output deterministic |
| **P3 Description** | `description.py` + fact check | Generated text passes the fact check; original kept in `description_source` |
| **P4 Floor-plan regeneration** | `floorplans.py` (download, prompt, retry) | 16 regenerated images saved locally |
| **P5 QA** | `qa.py` OCR + vision + plan-details checks, review folder | Bad generations land in `review/` with reasons; bedroom/toilet/extras counts verified for every published image |
| **P6 Upload + links** | `storage.py`, write `project.homish.json` | Every published image opens at its public URL |
| **P7 Hardening** | concurrency, 429 backoff, idempotent reruns, run summary | A second run makes **0** model calls; batch of 5 projects completes |
| **Later** | Human review UI for `needs_review`; SVG redraw (D5); Cloud Run job + Cloud Scheduler | — |

---

## 9. Testing

- **Unit:** watermark placement/opacity; info-strip text from `plan_context`; manifest cache keys; number extraction for the fact check; dimension-string regex.
- **Name parser:** table test over all 16 current names, e.g. `3BHK+4T+Study+Servant Room (12), …` → `{3, 4, ["Study","Servant Room"], "12"}`; `4BHK (16), …` → toilets `null`; `2 BHK (14), …` (with a space) → bedrooms 2. Area in the name must equal `plans[].area_sqft`.
- **Golden set:** 10 hand-picked floor plans (clean, scanned, low-res, heavily watermarked). Record the QA pass rate and eyeball every output for prompt version `fp-v1`. Gate new prompt versions on not regressing that set.
- **Cost guard:** `--dry-run` before every batch; budget alerts (§2.2); `max_attempts` caps retries per image.
- **Manual acceptance:** for Prestige Shantiniketan, compare all 16 published plans side by side with the originals.

---

## 10. Cost & volume

Per project: about (number of 2D plans) × (1 generation + 1 vision check) + 1 description call, with retries only on QA failure. Prestige Shantiniketan: 16 images → about 32–48 model calls + 1 text call. Check current per-image and per-token prices on the Vertex AI pricing page before large batches. Because of the manifest, each image is paid for once per prompt version.

---

## 11. Open questions

1. D1: legal sign-off on regenerating and re-watermarking third-party floor plans?
2. Final public domain for images: keep `storage.googleapis.com` or set up `media.homish.in` now?
3. Should `needs_review` plans show the plan placeholder ("Floor plan coming soon") on the site, or hide the plan card?
4. Description length and tone: 120–180 words OK? Any brand-voice examples to include in the prompt?
5. Should 3D images also be redrawn later, or always dropped from Homish pages?
6. Info strip on the image (default on) or details shown only as HTML next to the image on the website? Should "Ready To Move" status appear in the strip?
