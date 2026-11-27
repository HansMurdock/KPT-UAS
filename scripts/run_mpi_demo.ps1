# Quick Mode 1 (HPC MPI) 4096x4096 Render Command
param(
    [string]$Scene = "raytrace_studio",
    [int]$Workers = 8,
    [int]$Width = 4096,
    [int]$Height = 4096,
    [int]$TileSize = 128,
    [int]$Spp = 2,
    [ValidateSet("dynamic", "static")]
    [string]$Scheduling = "dynamic"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$env:NUMBA_NUM_THREADS = "1"
$MpiRanks = if ($Workers -eq 1) { 1 } else { $Workers + 1 }

Write-Host "Launching MPI Render: scene=$Scene ${Width}x${Height} tile=$TileSize workers=$Workers ($MpiRanks MPI ranks)..." -ForegroundColor Cyan
mpiexec -n $MpiRanks "$ProjectRoot\.venv\Scripts\python.exe" -m src.mpi_engine.mpi_render `
    --scene $Scene `
    --width $Width `
    --height $Height `
    --tile-size $TileSize `
    --spp $Spp `
    --scheduling $Scheduling `
    --save-image
