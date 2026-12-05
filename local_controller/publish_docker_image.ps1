<#
.SYNOPSIS
  One-click cloud Docker image build & RunPod template binder (ZERO local Docker Desktop required!).
  Uses GitHub Actions (free Ubuntu runner) to build `cloud_scripts/Dockerfile.wm-worker-v11`,
  pushes `ghcr.io/<github-user>/wm-worker:v11`, and binds it to RunPod template `7mfwt2hpqn`.
#>
param(
    [string]$RepoName = "wm-worker-image",
    [string]$Tag = "v11"
)

# Windows PowerShell 5.1 treats ANY native command stderr line as terminating if ErrorActionPreference=Stop!
# Keep Continue and explicitly check $LASTEXITCODE after every step.
$ErrorActionPreference = "Continue"
$ClusterRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $ClusterRoot ".venv\Scripts\python.exe"

Write-Host "=== [1/4] Syncing latest 7 V11 skills + scripts ===" -ForegroundColor Cyan
& $Py (Join-Path $PSScriptRoot "sync_v5_skills.py")
if ($LASTEXITCODE -ne 0) { throw "sync_v5_skills.py failed with exit code $LASTEXITCODE" }

Write-Host "`n=== [2/4] Checking GitHub CLI authentication ===" -ForegroundColor Cyan
& gh auth status 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "GitHub CLI not logged in yet. Starting interactive browser login..." -ForegroundColor Yellow
    Write-Host "Tip: Press Enter to open browser, paste the 8-char code shown below, and approve!" -ForegroundColor Yellow
    & gh auth login -h github.com -p https -w -s "repo,write:packages,workflow"
    if ($LASTEXITCODE -ne 0) { throw "gh auth login failed (exit code $LASTEXITCODE)." }
}
& gh auth setup-git 2>&1 | Out-Null
$ghUser = (& gh api user --jq ".login" 2>$null | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $ghUser) { throw "Could not resolve GitHub username after login." }
Write-Host "Logged in as GitHub user: $ghUser" -ForegroundColor Green

Push-Location $ClusterRoot
try {
    Write-Host "`n=== [3/4] Pushing clean Docker context (secrets excluded via .gitignore) ===" -ForegroundColor Cyan
    if (-not (Test-Path ".git")) {
        & git init -b main
        if ($LASTEXITCODE -ne 0) { throw "git init failed." }
    }
    & git add .gitignore .dockerignore .github/workflows/build-wm-worker-v11.yml cloud_skill cloud_scripts
    if ($LASTEXITCODE -ne 0) { throw "git add failed." }

    $diff = (& git status --porcelain | Out-String).Trim()
    if ($diff) {
        & git commit -m "chore: sync V11 pre-baked 4090 worker image ($Tag)"
        if ($LASTEXITCODE -ne 0) { throw "git commit failed." }
    } else {
        Write-Host "Working tree already clean & committed." -ForegroundColor DarkGray
    }

    & gh repo view "$ghUser/$RepoName" 2>&1 | Out-Null
    $repoExists = ($LASTEXITCODE -eq 0)
    if (-not $repoExists) {
        # Public repo ensures GHCR package is pullable by RunPod without extra Docker Registry credentials!
        & gh repo create "$ghUser/$RepoName" --public --source . --remote origin --push
        if ($LASTEXITCODE -ne 0) { throw "gh repo create/push failed." }
    } else {
        & git remote get-url origin 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            & git remote set-url origin "https://github.com/$ghUser/$RepoName.git"
        } else {
            & git remote add origin "https://github.com/$ghUser/$RepoName.git"
        }
        & git push -u origin main
        if ($LASTEXITCODE -ne 0) { throw "git push failed." }
    }

    Write-Host "`n=== [4/4] Triggering GitHub Actions build & watching completion ===" -ForegroundColor Cyan
    Start-Sleep -Seconds 3
    & gh workflow run build-wm-worker-v11.yml -f "tag=$Tag" 2>&1 | Out-Null
    Start-Sleep -Seconds 5
    $runId = (& gh run list --workflow=build-wm-worker-v11.yml --limit 1 --json databaseId --jq ".[0].databaseId" | Out-String).Trim()
    if (-not $runId) { throw "Could not find GitHub Actions workflow run ID. Check https://github.com/$ghUser/$RepoName/actions" }
    Write-Host "Watching GitHub Actions Run #$runId (takes ~6-9 min; see https://github.com/$ghUser/$RepoName/actions/runs/$runId)..." -ForegroundColor Yellow
    & gh run watch $runId --exit-status
    if ($LASTEXITCODE -ne 0) { throw "GitHub Actions build failed! Inspect logs at https://github.com/$ghUser/$RepoName/actions/runs/$runId" }

    $img = "ghcr.io/$($ghUser.ToLower())/wm-worker:$Tag"
    Write-Host "`nBinding pre-baked image $img to RunPod template 7mfwt2hpqn..." -ForegroundColor Cyan
    & $Py (Join-Path $PSScriptRoot "update_runpod_template.py") --image $img
    if ($LASTEXITCODE -ne 0) { throw "update_runpod_template.py failed." }
    Write-Host "`nALL DONE! Every fresh 4090 pod will now boot pre-baked V11 in ~30 seconds!" -ForegroundColor Green
    Write-Host "IMPORTANT: Make sure package $img is set to Public in GitHub -> Profile -> Packages -> wm-worker -> Package settings!" -ForegroundColor Yellow
} finally {
    Pop-Location
}
