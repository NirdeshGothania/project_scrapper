# Homish Enrichment Pipeline: Plan & Implementation Plan

**Scope:** add an *enrichment* step after the 99acres scraper that

1. regenerates every **2D floor plan image** with Vertex AI (Gemini image model),
2. stamps the **Homish watermark** (`assets/homish_logo.png`) on each image,
3. uploads the result to Google Cloud Storage and writes the **new image links** into the project JSON,
4. rewrites `overview.description` with **Gemini 3.8 Flash**.

**Status:** ✅ **implemented** (phases P1–P7; see §12). Waiting on the GCP setup in §2 (phase P0) for the first live run.
Offline tests pass: `python -m unittest tests.test_enrich -v`.

---

## 0. Decisions to confirm before building

| # | Decision | Recommendation |
|---|----------|----------------|
| D1 | **Rights to floor-plan images.** The 2D plans are the builder's material, hosted by 99acres. Redrawing them and replacing their watermark with ours can raise copyright and 99acres Terms-of-Use issues. | Get a legal opinion. Prefer builder-supplied plans or a builder partnership where possible. The pipeline stores the source URL per image so provenance is always traceable. |
| D2 | **AI fidelity.** Image models can silently change wall positions, room labels or dimensions. A wrong floor plan misleads buyers. | Run an automated check on every image (§4.4). An image that fails is **not published** and goes to a human review queue. |
| D3 | **Image model.** ✅ **Updated (§13): a model list with automatic fallback.** | `["gemini-3-pro-image", "gemini-3.1-flash-image", "gemini-2.5-flash-image"]`, best first; a model the project can't use is skipped. The text model `gemini-3.8-flash` reads the plan, reviews redraws and writes descriptions. None of them run reliably on a Free Trial account (§13.1). |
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

Do this once, signed in as **contact@homish.in**, on project **Homish** (`homish-515119`, number `586298363463`).
Run the commands in **PowerShell**. After each block you can run `python enrich.py --check` to see what is still missing.

### 2.1 Install the CLI and log in

1. Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install → *Windows* → run the installer, then **open a new PowerShell window**.
2. Log in and select the project:
   ```powershell
   gcloud auth login contact@homish.in
   gcloud config set project homish-515119
   gcloud config get-value account      # must print contact@homish.in
   ```
3. Set up **Application Default Credentials (ADC)**. The Python code uses these automatically; no key files.
   ```powershell
   gcloud auth application-default login      # browser opens: choose contact@homish.in
   gcloud auth application-default set-quota-project homish-515119
   ```
   ⚠️ **This PC already has ADC for another account/project** (`knowyourtripsdev-455416`). Step 3 replaces it.
   If another project on this PC still needs those credentials, either re-run its own `application-default login` when switching back,
   or use separate gcloud configurations (`gcloud config configurations create homish`).

### 2.2 Billing

4. Console → **Billing** → *Account management* → confirm a billing account is **linked to `homish-515119`**. Vertex AI and Cloud Storage don't work without billing.
   - **It must be a verified, paid account, not a Free Trial** (tested results in §13.1: on the trial every Gemini model, image and text, is refused after a few calls). Gemini 3 image models refuse Free Trial accounts with `403 PERMISSION_DENIED: Access requires an eligible paid billing account in a supported region`. Fix: Billing → **Overview** → **Upgrade** / **Activate full account**. Your free-trial credit is kept and is still used first. Allow a few minutes after upgrading.
5. Console → **Billing → Budgets & alerts → Create budget**: scope = project `homish-515119`, amount e.g. ₹5,000/month, alerts at 50 / 90 / 100 %, email to contact@homish.in.

### 2.3 Enable the APIs

6. ```powershell
   gcloud services enable aiplatform.googleapis.com storage.googleapis.com
   gcloud services list --enabled --filter="name:(aiplatform OR storage)"
   ```
   (Without this, `--check` shows: *"Agent Platform API has not been used in project homish-515119 before or it is disabled"*.)

### 2.4 Model access

7. Console → **Vertex AI → Model Garden**. Open the cards for **`gemini-3.8-flash`** and **`gemini-3-pro-image`** (and `gemini-3.1-flash-image` if you want the cheaper image model). Accept any terms, and note which regions are listed. The code uses the **`global`** endpoint (`[gcp] location` in `enrich.config.toml`). If a model is not on `global`, set `location = "us-central1"` (or a listed region).
8. Console → **IAM & Admin → Quotas & system limits**, filter *Vertex AI* + the model names. Check requests-per-minute. If batch runs log `429` retries constantly, request an increase or lower `[floorplans] concurrency`.

### 2.5 Cloud Storage bucket (public read, decision D4)

9. Create the bucket (Mumbai, close to Indian users):
   ```powershell
   gcloud storage buckets create gs://homish-media --location=asia-south1 --uniform-bucket-level-access
   ```
   Bucket names are global. If `homish-media` is taken, use e.g. `homish-media-515119` and set
   `bucket` and `public_base_url` in `enrich.config.toml` to match.
10. Make the bucket publicly readable (only objects in this bucket become public):
    ```powershell
    gcloud storage buckets update gs://homish-media --no-public-access-prevention
    gcloud storage buckets add-iam-policy-binding gs://homish-media --member=allUsers --role=roles/storage.objectViewer
    ```
11. **If step 10 fails**, an organisation policy is blocking public access. Google Workspace organisations created after 2024 enforce two policies by default:
    - `storage.publicAccessPrevention` → error mentions *public access prevention*
    - `iam.allowedPolicyMemberDomains` (Domain restricted sharing) → error: *"One or more users named in the policy do not belong to a permitted customer"*

    Override both **for this project only** (needs the *Organization Policy Administrator* role; the Workspace super admin can grant it):
    ```powershell
    gcloud organizations list                                   # note the ORGANIZATION_ID
    gcloud organizations add-iam-policy-binding ORGANIZATION_ID --member=user:contact@homish.in --role=roles/orgpolicy.policyAdmin
    ```
    Create `pap.yaml`:
    ```yaml
    name: projects/homish-515119/policies/storage.publicAccessPrevention
    spec:
      rules:
      - enforce: false
    ```
    Create `drs.yaml`:
    ```yaml
    name: projects/homish-515119/policies/iam.allowedPolicyMemberDomains
    spec:
      rules:
      - allowAll: true
    ```
    ```powershell
    gcloud org-policies set-policy pap.yaml
    gcloud org-policies set-policy drs.yaml
    ```
    Wait 2–5 minutes, then repeat step 10.
12. Optional, later: Cloud CDN + custom domain `media.homish.in` in front of the bucket; then change `public_base_url`.

### 2.6 Service account (only for servers / scheduled runs)

On your laptop, ADC from step 3 is enough. For a VM, Cloud Run job or CI:

13. ```powershell
    gcloud iam service-accounts create homish-enricher --display-name="Homish enrichment pipeline"
    gcloud projects add-iam-policy-binding homish-515119 --member="serviceAccount:homish-enricher@homish-515119.iam.gserviceaccount.com" --role="roles/aiplatform.user"
    gcloud storage buckets add-iam-policy-binding gs://homish-media --member="serviceAccount:homish-enricher@homish-515119.iam.gserviceaccount.com" --role="roles/storage.objectAdmin"
    ```
14. Attach the service account to the Cloud Run job / VM. **Avoid JSON key files**; if one is unavoidable, keep it outside the repo and in `.gitignore`.

### 2.7 Verify

15. ```powershell
    pip install -r requirements.txt
    python enrich.py --check            # credentials, Vertex text model, bucket write + public read
    python enrich.py --check-image      # also one image-model call (a few rupees)
    ```
    Expected:
    ```
    [OK]   Application Default Credentials ... project homish-515119
    [OK]   Vertex AI API + text model - gemini-3.8-flash replied 'OK'
    [OK]   Image model - gemini-3-pro-image returned ... bytes
    [OK]   Cloud Storage bucket write + public read OK
    ```
16. First real run, on one project:
    ```powershell
    python enrich.py output\prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172\project.json --dry-run
    python enrich.py output\prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172\project.json --only description
    python enrich.py output\prestige-shantiniketan-whitefield-bangalore-east-npxid-r4172\project.json --only floorplans --local
    ```
    `--local` keeps the finished images on disk (`output/<slug>/homish_media/`) so you can check them before anything is uploaded. When they look right, run again without `--local`. Cached results are reused, so only the upload happens.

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
- title banners, captions and area boxes outside the plan (e.g. "3 BED ROOM", "Level 2 Type D1", "SALEABLE AREA 1,757 SQFT")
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

- Line 1: `{bedrooms} BHK` + extras + `· {toilets} Toilets` (omitted if unknown). `Type {variant}` only if `show_variant_in_strip = true` (see §12 note 1).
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

---

## 12. Implementation status & notes

| Phase | Status | Where |
|-------|--------|-------|
| P0 GCP setup | ⏳ to do (§2) | `python enrich.py --check` verifies it |
| P1 Skeleton | ✅ | `enrich.py`, `homish_enrich/config.py`, `gcp.py`, `manifest.py` |
| P2 Plan context + watermark | ✅ | `homish_enrich/plan_context.py`, `watermark.py`; all 16 Prestige names parse |
| P3 Description | ✅ | `homish_enrich/description.py` |
| P4 Floor-plan regeneration | ✅ | `homish_enrich/floorplans.py` |
| P5 QA | ✅ | `homish_enrich/qa.py` |
| P6 Upload + links | ✅ | `homish_enrich/storage.py` (`GCSUploader`, `LocalUploader` for `--local`) |
| P7 Hardening | ✅ | thread pool, 429/5xx backoff, atomic manifest, rerun = 0 model calls (tested) |
| Tests | ✅ | `tests/test_enrich.py` (10 tests, Vertex + GCS faked) |

**Decisions made while implementing** (differences from the sections above):

1. **Variant number not printed in the info strip.** The `(12)` in 99acres image names is 99acres' own index, not the builder's unit type. For example, plan `(8)` is labelled "Type D1" on the drawing itself. Printing "Type 8" would mislead buyers, so `show_variant_in_strip = false` by default. The variant is still used in the file name to keep names unique.
2. **Captions removed from the redraw.** The prompt also removes title banners, captions and area boxes from the original ("3 BED ROOM", "Level 2 Type D1", "SALEABLE AREA 1,757 SQFT"), because the info strip carries the correct details.
3. **OCR normalisation.** RapidOCR drops `'` and `"`, so `12'0"X14'0"` is read as `120X140`. The text check compares normalised tokens and uses tolerant thresholds (`[qa]` in the config: 80% dimension recall, 80% label recall, at most 1 new dimension). The Gemini vision check is the main gate.
4. **File-name hash.** `sha8 = sha256(source_sha256 | prompt_version | image_model)[:8]`, so a new prompt version or model always gives a new URL, which keeps the immutable cache headers safe.
5. **`needs_review` is cached too.** A rerun doesn't pay again for images that already failed. Use `--retry-review` to regenerate them after changing the prompt or model.
6. **Builder name counts as foreign branding** in the OCR check (e.g. "PRESTIGE" printed on the redraw fails QA).
7. **Description fact check** ignores numbers in the original 99acres text: they are given to the model as background only and may not be repeated unless they also appear in the facts.

**Output files per project** (`output/<slug>/`):

| File | Content |
|------|---------|
| `project.homish.json` | enriched record: `homish` block per 2D image, `unit_spec` per plan, new description, `meta.enrichment` |
| `enrich_manifest.json` | cache + audit trail per image and description |
| `floorplans_homish/*.png` | local copy of every published image |
| `review/<key>/` | `original.*`, `attempt_N.png`, `qa.json` for every image that needs a person |
| `homish_media/` | only with `--local`: images instead of a GCS upload |
| `floorplans_homish/raw/` | the model's output before strip + watermark (usable as a new style reference) |
| `raw/floorplan_src/` | downloaded 99acres originals, so reruns don't download again |

---

## 13. fp-v2: model list, approved style, plan spec (Nov 2026)

### 13.1 Free Trial accounts can't run this flow

Tested on `homish-515119` on 23 Nov 2026, with the billing account still on **Free trial** and showing **"an administrator must verify this account"**:

| Call | Result |
|------|--------|
| First call to `gemini-2.5-flash-image` | ✅ image returned |
| `gemini-3-pro-image`, `gemini-3.1-flash-image` | 403 `Access requires an eligible paid billing account in a supported region` |
| Repeated `gemini-3.8-flash` (text) calls on `global` | 1st ✅, then 403 every time, still 403 after waiting 45 s between calls for 4 minutes |
| Same models on `us-central1` / `asia-south1` | 404: these models are only served on `global` |

So a Free Trial account gets a handful of Gemini calls and is then refused for **every** model, image and text. No model choice or code change gets around it. To run the pipeline:

1. Billing → Overview → **Verify account** (red banner).
2. **Free trial account ▾** → **Upgrade**. Unused trial credit stays on the account. Whether Google applies it to Gemini on Vertex AI is shown under Billing → **Credits** and **Reports** after the first run; some reports say trial credit stopped covering Gemini for accounts that upgraded after 16 Nov 2026, so check before a large batch.
3. `python enrich.py --check --check-image` must show `[OK]` for the text model and at least one image model.

When a 403 does happen, the run now stops with one clear message instead of failing every image; unfinished images are picked up by the next run.

### 13.2 Work split between models

| Step | Model | Calls per plan |
|------|-------|----------------|
| Plan spec: list every room label + dimension exactly as written, count bedrooms/toilets | text (`gemini-3.8-flash`) | 1, cached per source image |
| Pre-check: drawing vs listing (bedrooms/toilets) | none (code) | 0; a mismatch goes to review **before** any image is paid for |
| Redraw | image model list | 1-3 |
| Vision review (original vs redraw) | text | 1 per attempt |
| OCR dimension/label check, info strip, watermark | none (RapidOCR + Pillow) | 0 |

### 13.3 The approved style (1,359 sq.ft Type C1)

`assets/floorplan_style/original.png` + `homish.png` is the worked example sent with **every** redraw request ("copy the STYLE of this example, the CONTENT of this plan"). `homish.png` was recovered from the published image by `tools/make_style_reference.py`, which cuts off the info strip and reverses the faint centre logo exactly. The prompt (`fp-v2`, `homish_enrich/floorplans.py`) also describes the style in words:

- white background, plan centred, no frame or legend
- charcoal `#2B2B2B` walls, thicker outer walls; very light warm grey floors; balconies, utility and shafts light grey with an outline
- thin Homish-green `#12B981` door leaves and swings in the original position/direction; windows as thin grey double lines
- flat light-grey furniture/fixture icons only where the original has them
- uppercase sans-serif labels, the dimension directly under the name, exact text ("TOI.", "BED RM-2", `12'0"X14'0"`)
- red entrance triangle / north arrow kept; titles, "Level 2 Type C1", "SALEABLE AREA ..." and all branding removed

To change the house style: pick a better result from `floorplans_homish/raw/`, run `python tools/make_style_reference.py --raw <png> --original <99acres image>`, and bump `prompt_version`.

### 13.4 Reliability fixes from the first real run

- **False "new dimension" failures.** The 3 BHK Type D2 plan failed 3 times although attempt 2 was a near-perfect redraw: OCR of the small, blurry 99acres original missed 5 dimensions, so the crisp redraw "added" them. The OCR check now uses the plan spec as the reference and only counts a dimension as new when it is in neither the spec nor the original. A real change (5'0" → 5'6") is still caught (tested).
- **Exact text.** The room checklist in the prompt lists every label and dimension; the vision reviewer is told that style differences are expected and only content counts.
- **Older good images kept.** Published images from `fp-v1` / `gemini-3-pro-image` stay published (`keep_published_*`); `needs_review` ones are retried with fp-v2.

### 13.5 Speed and scale

- Shared per-minute **rate limiter** (`[rate_limits]`) instead of hammering the API into 429s, so `concurrency = 3` per project and `--project-workers 2` across projects are safe.
- Plan spec, downloaded originals and every finished image are cached, so a rerun costs nothing for completed work.
- An unusable model costs one failed call per run, then is skipped.

### 13.6 Tests

`tests/test_enrich.py`: 21 offline tests. New ones cover the model fallback, all models refused, the rate limiter, the spec-based OCR check (the D2 case), pre-check before any image call, style reference + checklist in the prompt, keeping older published images while retrying old `needs_review`, the source-download cache, the legacy `image_model` config key, and the style-reference round trip (≤3/255 pixel error).
