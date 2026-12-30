@echo off
setlocal

cd /d "%~dp0"

set "BACKEND_PORT=8000"
:checkBackendPort
powershell -NoProfile -Command "if (Get-NetTCPConnection -State Listen -LocalPort %BACKEND_PORT% -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if not errorlevel 1 (
  set /a BACKEND_PORT+=1
  goto :checkBackendPort
)

set "FRONTEND_PORT=5173"
:checkFrontendPort
powershell -NoProfile -Command "if (Get-NetTCPConnection -State Listen -LocalPort %FRONTEND_PORT% -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if not errorlevel 1 (
  set /a FRONTEND_PORT+=1
  goto :checkFrontendPort
)

set "MONEYTRACKER_BACKEND_PORT=%BACKEND_PORT%"

echo === Money Tracker (DEV) ===
echo Backend: http://127.0.0.1:%BACKEND_PORT%
echo Frontend: http://localhost:%FRONTEND_PORT%
echo.

if not exist "venv\\Scripts\\python.exe" (
  echo ERROR: No se encuentra `venv\\Scripts\\python.exe`.
  pause
  exit /b 1
)

"venv\\Scripts\\python.exe" -m pip install -r "backend\\requirements.txt"
if errorlevel 1 goto :error

pushd "backend" >nul
start "MoneyTracker Backend" cmd /k ..\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port %BACKEND_PORT%
popd >nul

pushd "frontend" >nul
if not exist "node_modules" (
  npm install
  if errorlevel 1 goto :errorpop
)
start "MoneyTracker Frontend" cmd /k "npm run dev -- --port %FRONTEND_PORT% --strictPort"
popd >nul

timeout /t 2 /nobreak >nul
start "" "http://localhost:%FRONTEND_PORT%"

exit /b 0

:errorpop
popd >nul
:error
echo.
echo ERROR: Algo ha fallado. Mira el output arriba.
pause
exit /b 1
