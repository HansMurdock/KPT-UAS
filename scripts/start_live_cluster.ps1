# Start Distributed Render Farm Live Cluster (Local Windows Mode - No Docker Needed)
param(
    [int]$Workers = 6,
    [int]$Threads = 2,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "Starting Distributed 3D Ray Tracing & Fractal Render Farm ($Workers workers x $Threads threads)..." -ForegroundColor Cyan
Write-Host "Dashboard URL : http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host "Prometheus    : http://127.0.0.1:$Port/metrics" -ForegroundColor Yellow

& "$ProjectRoot\.venv\Scripts\python.exe" -m src.cluster.local_launcher --workers $Workers --threads $Threads --port $Port
