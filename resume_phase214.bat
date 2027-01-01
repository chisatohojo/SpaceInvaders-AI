@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase214 resume %*
exit /b %errorlevel%
