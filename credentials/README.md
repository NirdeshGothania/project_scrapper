# Google Cloud credentials

The pipeline calls Vertex AI (Gemini) to rewrite the project description. That call is the only Google Cloud
call it makes. It authenticates with **one service-account key file**:

```
credentials/homish-515119-sa.json
```

| | |
|---|---|
| Project | `Homish` (ID `homish-515119`, number `586298363463`) |
| Owner account | `contact@homish.in` |
| Service account | `homish-pipeline@homish-515119.iam.gserviceaccount.com` |
| Role | `roles/aiplatform.user` only |

Nobody runs `gcloud auth login`. The key file is enough. Its path is set in `enrich.config.toml`
under `[gcp] credentials_file`. To use a different path on one machine, set the env var
`HOMISH_GCP_CREDENTIALS_FILE`.

## Create the key (once, by the project owner)

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_gcp.ps1
python enrich.py --check
```

The script signs in `contact@homish.in` (only on the machine where it runs). It then enables
the Vertex AI API, creates the service account, grants it its role and writes the key here. Billing is
already linked to `homish-515119`.

The homish.in organisation (`contact-org`, ID `203438816161`) enforces Google's default policy
`iam.disableServiceAccountKeyCreation`, which blocks every key file. The script turns that policy off for
`homish-515119` only. Other projects in the organisation keep it. To do this it grants `contact@homish.in`,
which is Organization Administrator, the role `roles/orgpolicy.policyAdmin`.

On macOS or Linux, run the same steps by hand:

```bash
gcloud auth login contact@homish.in
gcloud config set project homish-515119
gcloud services enable aiplatform.googleapis.com iam.googleapis.com
gcloud iam service-accounts create homish-pipeline --display-name="Homish scraper pipeline"
gcloud projects add-iam-policy-binding homish-515119 \
  --member="serviceAccount:homish-pipeline@homish-515119.iam.gserviceaccount.com" --role="roles/aiplatform.user"
gcloud services enable orgpolicy.googleapis.com
gcloud organizations add-iam-policy-binding 203438816161 --member="user:contact@homish.in" --role="roles/orgpolicy.policyAdmin"
printf 'name: projects/homish-515119/policies/iam.disableServiceAccountKeyCreation\nspec:\n  rules:\n  - enforce: false\n' > /tmp/p.yaml
gcloud org-policies set-policy /tmp/p.yaml        # wait 1-2 minutes before the next command
gcloud iam service-accounts keys create credentials/homish-515119-sa.json \
  --iam-account=homish-pipeline@homish-515119.iam.gserviceaccount.com
```

## Give it to the other users

Copy `homish-515119-sa.json` into the `credentials/` folder of each checkout. Use a password manager or a
private drive. The file is git-ignored, so it is never committed. Anyone who has it can spend money on
the project's Vertex AI quota. If it leaks, rotate it:
`tools\setup_gcp.ps1 -RotateKey`, then delete the old key ID it lists.

If the key is missing, the pipeline still runs. Descriptions keep the scraped text, and Homish
marks them for a rewrite.
