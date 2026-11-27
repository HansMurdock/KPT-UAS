# Run Complete UAS KPT Benchmark Suite + Generate 300-DPI IEEE Charts
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "[1/2] Running Full 4096x4096 HPC Benchmark & Fault Tolerance Suite..." -ForegroundColor Cyan
& "$ProjectRoot\.venv\Scripts\python.exe" -m benchmarks.run_benchmarks

Write-Host "[2/2] Generating 300-DPI IEEE Performance Charts..." -ForegroundColor Cyan
& "$ProjectRoot\.venv\Scripts\python.exe" -m benchmarks.generate_charts

Write-Host "Done! Results in results/benchmark_results.json and results/charts/" -ForegroundColor Green
