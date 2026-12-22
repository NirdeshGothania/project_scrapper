<#
One-time Google Cloud setup for the Homish pipeline (project "Homish", id homish-515119, number 586298363463).

Run ONCE, by the owner of contact@homish.in, on any machine with the gcloud CLI:

    powershell -ExecutionPolicy Bypass -File tools\setup_gcp.ps1

It
  1. uses its own gcloud configuration "homish-515119" (your other gcloud configurations are not touched,
     and the previously active one is re-activated at the end),
  2. signs in contact@homish.in if that account is not signed in yet (browser, this one time only),
  3. enables the Vertex AI and IAM APIs on homish-515119,
  4. creates the service account homish-pipeline@homish-515119.iam.gserviceaccount.com,
  5. grants it roles/aiplatform.user (Gemini calls) - nothing else,
  6. allows key creation FOR THIS PROJECT ONLY: the homish.in organisation (contact-org) enforces
     iam.disableServiceAccountKeyCreation, Google's default for Workspace organisations. The script grants
     contact@homish.in roles/orgpolicy.policyAdmin on the organisation (it is Organization Administrator) and
     sets a project-level exception; every other project of the organisation stays protected,
  7. writes the key to credentials\homish-515119-sa.json.

Then copy credentials\homish-515119-sa.json to the same place in every user's checkout (password manager /
private drive - never email, never git). Users never run `gcloud auth login`.

Re-run with -RotateKey to replace the key (the old keys are listed so you can delete them).
#>
param(
    [string]$Account = "contact@homish.in",
    [string]$Project = "homish-515119",
    [string]$ServiceAccountName = "homish-pipeline",
    [string]$KeyFile = (Join-Path (Split-Path -Parent $PSScriptRoot) "credentials\homish-515119-sa.json"),
    [switch]$RotateKey
)

$ErrorActionPreference = "Continue"   # gcloud writes progress to stderr; failures are checked via exit codes
$ConfigName = "homish-515119"
$SaEmail = "$ServiceAccountName@$Project.iam.gserviceaccount.com"

function Assert-Ok([string]$What) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $What (exit code $LASTEXITCODE)" -ForegroundColor Red
        throw "setup stopped"
    }
    Write-Host "  [OK] $What" -ForegroundColor Green
}

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    Write-Host "gcloud CLI not found. Install it: https://cloud.google.com/sdk/docs/install" -ForegroundColor Red
    exit 1
}

$previous = (gcloud config configurations list --filter="is_active=true" --format="value(name)") | Select-Object -First 1
try {
    # 1. a dedicated configuration
    $exists = gcloud config configurations list --filter="name=$ConfigName" --format="value(name)"
    if (-not $exists) {
        gcloud config configurations create $ConfigName --no-activate | Out-Null
        Assert-Ok "create gcloud configuration $ConfigName"
    }
    gcloud config configurations activate $ConfigName | Out-Null
    Assert-Ok "activate gcloud configuration $ConfigName"

    # 2. sign in the owner account (only if needed)
    $signedIn = gcloud auth list --filter="account=$Account" --format="value(account)"
    if (-not $signedIn) {
        Write-Host "A browser opens: sign in as $Account" -ForegroundColor Yellow
        gcloud auth login $Account
        Assert-Ok "sign in $Account"
    }
    gcloud config set account $Account 2>$null | Out-Null
    Assert-Ok "use account $Account"
    gcloud config set project $Project 2>$null | Out-Null
    Assert-Ok "use project $Project"

    # billing is required for Vertex AI (a warning only: the billing API may not be enabled yet)
    $billing = gcloud billing projects describe $Project --format="value(billingEnabled)" 2>$null
    if ($billing -ne "True") {
        Write-Host "  [WARN] could not confirm billing on $Project. Vertex AI needs a billing account linked:" -ForegroundColor Yellow
        Write-Host "         https://console.cloud.google.com/billing/linkedaccount?project=$Project" -ForegroundColor Yellow
    } else {
        Write-Host "  [OK] billing enabled on $Project" -ForegroundColor Green
    }

    # 3. APIs
    gcloud services enable aiplatform.googleapis.com iam.googleapis.com --project $Project
    Assert-Ok "enable Vertex AI + IAM APIs"

    # 4. service account
    gcloud iam service-accounts describe $SaEmail --project $Project 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        gcloud iam service-accounts create $ServiceAccountName --project $Project `
            --display-name="Homish scraper pipeline" --description="Vertex AI calls from scraper_99acres.py / enrich.py"
        Assert-Ok "create service account $SaEmail"
        Start-Sleep -Seconds 10   # a new service account takes a moment to become visible to IAM
    } else {
        Write-Host "  [OK] service account $SaEmail exists" -ForegroundColor Green
    }

    # 5. the one role it needs (retried: IAM propagation)
    for ($i = 1; $i -le 5; $i++) {
        gcloud projects add-iam-policy-binding $Project --member="serviceAccount:$SaEmail" `
            --role="roles/aiplatform.user" --condition=None --quiet 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { break }
        Start-Sleep -Seconds (5 * $i)
    }
    Assert-Ok "grant roles/aiplatform.user to $SaEmail"

    if ((Test-Path $KeyFile) -and -not $RotateKey) {
        Write-Host "  [OK] key file already exists: $KeyFile (use -RotateKey to replace it)" -ForegroundColor Green
    } else {
        # 6. project-level exception to the organisation's "no service-account keys" policy
        $org = (gcloud projects get-ancestors $Project --format="csv[no-heading](id,type)") |
            Where-Object { $_ -like "*,organization" } | ForEach-Object { ($_ -split ",")[0] } | Select-Object -First 1
        if ($org) {
            gcloud services enable orgpolicy.googleapis.com --project $Project
            Assert-Ok "enable Organization Policy API"
            gcloud organizations add-iam-policy-binding $org --member="user:$Account" `
                --role="roles/orgpolicy.policyAdmin" --condition=None --quiet 2>$null | Out-Null
            Assert-Ok "grant roles/orgpolicy.policyAdmin on organization $org to $Account"
            $tmp = Join-Path $env:TEMP "homish-orgpolicy"
            New-Item -ItemType Directory -Force $tmp | Out-Null
            foreach ($constraint in @("iam.disableServiceAccountKeyCreation", "iam.managed.disableServiceAccountKeyCreation")) {
                $yaml = Join-Path $tmp "$constraint.yaml"
                @("name: projects/$Project/policies/$constraint", "spec:", "  rules:", "  - enforce: false") |
                    Set-Content -Path $yaml -Encoding ascii
                for ($i = 1; $i -le 5; $i++) {   # the new policyAdmin role takes a moment to apply
                    gcloud org-policies set-policy $yaml --project $Project 2>$null | Out-Null
                    if ($LASTEXITCODE -eq 0) { break }
                    Start-Sleep -Seconds (10 * $i)
                }
                if ($LASTEXITCODE -eq 0) {
                    Write-Host "  [OK] $constraint not enforced on project $Project" -ForegroundColor Green
                } elseif ($constraint -like "iam.managed.*") {
                    Write-Host "  [--] $constraint not set (not used by this organisation)" -ForegroundColor DarkGray
                } else {
                    Assert-Ok "allow service-account keys on $Project ($constraint)"
                }
            }
        }

        # 7. key file (retried: an org-policy change takes up to a few minutes to apply)
        New-Item -ItemType Directory -Force (Split-Path -Parent $KeyFile) | Out-Null
        if (Test-Path $KeyFile) { Remove-Item $KeyFile -Force -Confirm:$false }
        for ($i = 1; $i -le 10; $i++) {
            gcloud iam service-accounts keys create $KeyFile --iam-account $SaEmail --project $Project
            if ($LASTEXITCODE -eq 0) { break }
            Write-Host "  key creation refused (policy change still applying?) - retrying in 30 s ($i/10)" -ForegroundColor Yellow
            Start-Sleep -Seconds 30
        }
        Assert-Ok "write key $KeyFile"
        Write-Host "  Keys of ${SaEmail} (delete old ones with: gcloud iam service-accounts keys delete KEY_ID --iam-account $SaEmail):"
        gcloud iam service-accounts keys list --iam-account $SaEmail --project $Project --managed-by=user
    }

    Write-Host ""
    Write-Host "Done. Check it:   python enrich.py --check" -ForegroundColor Cyan
    Write-Host "Then copy $KeyFile to credentials\homish-515119-sa.json in every user's checkout." -ForegroundColor Cyan
}
finally {
    if ($previous -and $previous -ne $ConfigName) {
        gcloud config configurations activate $previous 2>$null | Out-Null
        Write-Host "(gcloud configuration '$previous' is active again)"
    }
}
