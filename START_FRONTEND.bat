@echo off
cd /d "%~dp0frontend"
echo Starting frontend from: %CD%
echo.
call npm install
echo.
call npm run dev
echo.
echo === FRONTEND STOPPED (see error above) ===
pause
