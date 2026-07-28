# SnoutID Start Script (PowerShell)
# Usage: Right-click -> Run with PowerShell, or run: .\start.ps1

$ErrorActionPreference = "Continue"

# Get current script directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Project root (parent of web-service)
$RootDir = Split-Path -Parent $ScriptDir

# Paths
$PythonExe = Join-Path $RootDir "venv\Scripts\python.exe"
$InferenceScript = Join-Path $RootDir "python-service\inference_server.py"
$ApiDir = $ScriptDir

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  SnoutID - Start Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Python not found: $PythonExe" -ForegroundColor Red
    Write-Host "Please create venv first: python -m venv venv"
    Read-Host "Press Enter to exit"
    exit 1
}

# Check inference script
if (-not (Test-Path $InferenceScript)) {
    Write-Host "[ERROR] inference_server.py not found: $InferenceScript" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# Start Python inference server
Write-Host "[1/2] Starting Inference Server (Python)..." -ForegroundColor Yellow
$inferenceProc = Start-Process -FilePath $PythonExe `
    -ArgumentList $InferenceScript, "--port", "8000" `
    -WorkingDirectory (Join-Path $RootDir "python-service") `
    -PassThru
Write-Host "  PID: $($inferenceProc.Id)"

# Wait for server to start
Write-Host "  Waiting 5 seconds for server to start..."
Start-Sleep -Seconds 5

# Start Go API server
Write-Host "[2/2] Starting API Server (Go)..." -ForegroundColor Yellow
$apiProc = Start-Process -FilePath "go" `
    -ArgumentList "run", "main.go" `
    -WorkingDirectory $ApiDir `
    -PassThru
Write-Host "  PID: $($apiProc.Id)"

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  SnoutID started!" -ForegroundColor Green
Write-Host "  API: http://localhost:8001"
Write-Host "  Inference: http://localhost:8000"
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "Press Enter to stop all servers..."

# Wait for user input
Read-Host

# Cleanup
Write-Host "Stopping servers..."
if (-not $inferenceProc.HasExited) {
    Stop-Process -Id $inferenceProc.Id -Force
}
if (-not $apiProc.HasExited) {
    Stop-Process -Id $apiProc.Id -Force
}
Write-Host "Done."
