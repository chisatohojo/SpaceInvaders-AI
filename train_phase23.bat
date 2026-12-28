@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase23 train %*
exit /b %errorlevel%
