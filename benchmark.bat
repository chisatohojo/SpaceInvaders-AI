@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\ready-phase1" call setup.bat
if not exist ".venv\ready-phase1" exit /b 1
".venv\Scripts\python.exe" -m phase1 benchmark %*
exit /b %errorlevel%
