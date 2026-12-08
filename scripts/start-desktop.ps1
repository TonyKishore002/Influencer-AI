param(
    [string]$BackendUrl = "http://127.0.0.1:8765",
    [switch]$DevMode
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $RepoRoot "frontend"

$env:STAINCY_BACKEND_URL = $BackendUrl
Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
Set-Location $FrontendDir

if ($DevMode) {
    Write-Host "Starting STAINCY Electron app in Vite dev mode..." -ForegroundColor Cyan
    npm run dev:electron
} else {
    Write-Host "Building & launching STAINCY compact desktop window..." -ForegroundColor Cyan
    npm run start:electron
}
