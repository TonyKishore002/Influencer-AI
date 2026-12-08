param(
    [switch]$DevMode
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BackendScript = Join-Path $PSScriptRoot "start-backend.ps1"
$DesktopScript = Join-Path $PSScriptRoot "start-desktop.ps1"

Write-Host "Launching STAINCY Core Life System..." -ForegroundColor Cyan
$backendJob = Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$BackendScript`"" -PassThru -WindowStyle Minimized

# Wait up to 12s for the fresh backend to come up cleanly on 127.0.0.1:8765
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8765/api/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if ($resp.StatusCode -eq 200) { break }
    } catch {
        Start-Sleep -Milliseconds 400
    }
}

try {
    if ($DevMode) {
        & $DesktopScript -DevMode
    } else {
        & $DesktopScript
    }
} finally {
    if ($backendJob) {
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($backendJob.Id)" -ErrorAction SilentlyContinue
        foreach ($child in $children) {
            Write-Host "Stopping STAINCY child process ($($child.ProcessId))..." -ForegroundColor Yellow
            Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue
        }
        if (!$backendJob.HasExited) {
            Write-Host "Stopping STAINCY backend shell ($($backendJob.Id))..." -ForegroundColor Yellow
            Stop-Process -Id $backendJob.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
