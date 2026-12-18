@echo off
setlocal

set "ROOT=%~dp0"
set "VENV_SCRIPTS=%ROOT%.venv\Scripts"

if not exist "%VENV_SCRIPTS%\python.exe" (
    echo [ERROR] Python virtual environment not found at "%VENV_SCRIPTS%\python.exe".
    pause
    exit /b 1
)

where cloudflared >nul 2>&1
if errorlevel 1 (
    echo [INFO] cloudflared is not installed yet.
    echo Run this once to install it free via winget:
    echo     winget install Cloudflare.cloudflared
    echo.
    echo Starting local FastAPI server anyway at http://127.0.0.1:8000 ...
    set "PATH=%VENV_SCRIPTS%;%PATH%"
    cd /d "%ROOT%backend"
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
    exit /b 0
)

set "PATH=%VENV_SCRIPTS%;%PATH%"

echo ============================================================================
echo   MLNexus Local Backend + HTTPS Tunnel (for Vercel Frontend)
echo ============================================================================
echo   1. Starting FastAPI backend on http://127.0.0.1:8000
echo   2. Starting Cloudflare HTTPS tunnel below.
echo   3. Copy the "https://....trycloudflare.com" URL printed below and open:
echo      https://YOUR-VERCEL-APP.vercel.app/?api=https://YOUR-TUNNEL-URL
echo ============================================================================
echo.

start "MLNexus Local Backend (FastAPI)" /D "%ROOT%backend" cmd /k "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 2 /nobreak >nul
cloudflared tunnel --url http://127.0.0.1:8000

endlocal
