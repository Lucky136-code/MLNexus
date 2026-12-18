@echo off
setlocal

set "ROOT=%~dp0"
set "VENV_SCRIPTS=%ROOT%.venv\Scripts"
set "NODE_DIR=C:\Program Files\nodejs"

if not exist "%VENV_SCRIPTS%\python.exe" (
    echo [ERROR] Python virtual environment not found at "%VENV_SCRIPTS%\python.exe".
    pause
    exit /b 1
)

if exist "%NODE_DIR%\npm.cmd" (
    set "PATH=%NODE_DIR%;%PATH%"
)

where npm.cmd >nul 2>&1
if errorlevel 1 (
    echo [ERROR] npm.cmd not found. Install Node.js or ensure "%NODE_DIR%" exists.
    pause
    exit /b 1
)

set "PATH=%VENV_SCRIPTS%;%PATH%"

echo ========================================================
echo   MLNexus (AutoML Studio) - Starting Servers
echo ========================================================
echo   Backend  : http://127.0.0.1:8000
echo   API Docs : http://127.0.0.1:8000/docs
echo   Frontend : http://127.0.0.1:5173
echo ========================================================

start "MLNexus Backend (FastAPI)" /D "%ROOT%backend" cmd /k "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 2 /nobreak >nul

start "MLNexus Frontend (Vite)" /D "%ROOT%frontend" cmd /k "npm.cmd run dev -- --host 127.0.0.1 --port 5173"

timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:5173"

echo.
echo Both servers started in separate windows. Close those windows to stop them.
endlocal
