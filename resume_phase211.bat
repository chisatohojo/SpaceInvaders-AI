@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase211 resume %*
exit /b %errorlevel%
