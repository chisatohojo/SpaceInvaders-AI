@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase210 resume %*
exit /b %errorlevel%
