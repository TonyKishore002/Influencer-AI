param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $RepoRoot "backend"

# Cleanly replace any stale STAINCY uvicorn instance left holding this port
try {
    $listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($procId in $listeners) {
        if ($procId -and $procId -gt 0) {
            $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $procId" -ErrorAction SilentlyContinue
            if ($proc -and $proc.CommandLine -match 'uvicorn.*app\.main:app') {
                Write-Host "Stopping stale STAINCY backend process (PID $procId) on port $Port..." -ForegroundColor Yellow
                Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 700
            } elseif ($proc) {
                throw "Port $Port is already in use by another process (PID $procId): $($proc.Name)"
            }
        }
    }
} catch {
    Write-Warning $_
}

Set-Location $BackendDir
Write-Host "Starting STAINCY FastAPI backend on http://$BindHost`:$Port ..." -ForegroundColor Cyan
python -m uvicorn app.main:app --host $BindHost --port $Port
