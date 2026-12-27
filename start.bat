@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\ready-phase1" call setup.bat
if not exist ".venv\ready-phase1" goto error
"%PY%" watch.py %*
if errorlevel 1 goto error
exit /b 0
:error
echo Setup or playback failed. See above for details.
pause
exit /b 1
