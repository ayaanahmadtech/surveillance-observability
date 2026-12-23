$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$image = "ghcr.io/ayaanahmadtech/surveillance-observability:main"

Write-Host "Checking for application updates..."

# Identify the currently deployed image
$oldImage = docker inspect surveillance-exporter `
    --format '{{.Image}}'

if ($LASTEXITCODE -ne 0) {
    throw "Unable to identify the running exporter"
}

# Pull the latest published image
docker pull $image

if ($LASTEXITCODE -ne 0) {
    throw "Failed to download the latest image"
}

$newImage = docker image inspect $image `
    --format '{{.Id}}'

if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect the downloaded image"
}

# Avoid unnecessary deployments
if ($oldImage -eq $newImage) {

    Write-Host "Already running the latest image."
    exit 0
}

# Preserve the previous version
docker tag $oldImage surveillance-exporter:rollback

if ($LASTEXITCODE -ne 0) {
    throw "Unable to preserve previous image"
}

Write-Host "New version detected. Deploying..."

# Deploy and wait for health checks
docker compose up -d --no-deps --pull never `
    --wait --wait-timeout 120 exporter

if ($LASTEXITCODE -eq 0) {

    Write-Host "Deployment successful!" -ForegroundColor Green
    exit 0
}

# Rollback
Write-Host "Deployment failed. Rolling back..." -ForegroundColor Red

$env:EXPORTER_IMAGE = "surveillance-exporter:rollback"

try {

    docker compose up -d --no-deps --pull never `
        --wait --wait-timeout 120 exporter

    if ($LASTEXITCODE -ne 0) {
        throw "Rollback failed!"
    }

    Write-Host "Rollback successful." -ForegroundColor Yellow

} finally {

    Remove-Item Env:EXPORTER_IMAGE -ErrorAction SilentlyContinue
}

exit 1