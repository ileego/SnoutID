@echo off
echo ========================================
echo   SnoutID - Start Script
echo ========================================
echo.

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT_DIR=%%~fI"

set "VENV_PYTHON=%ROOT_DIR%\venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Python not found: %VENV_PYTHON%
    echo Please create venv first: python -m venv venv
    pause
    exit /b 1
)

if not exist "%ROOT_DIR%\python-service\inference_server.py" (
    echo [ERROR] inference_server.py not found
    pause
    exit /b 1
)

echo [1/2] Starting Inference Server (Python)...
start "SnoutID Inference Server" /d "%ROOT_DIR%\python-service" "%VENV_PYTHON%" inference_server.py --port 8000

echo Waiting 5 seconds for server to start...
timeout /t 5 /nobreak >nul

echo [2/2] Starting API Server (Go)...
start "SnoutID API Server" /d "%SCRIPT_DIR%" go run main.go

echo.
echo ========================================
echo   SnoutID started!
echo   API: http://localhost:8001
echo   Inference: http://localhost:8000
echo ========================================
echo.
pause
