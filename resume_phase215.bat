@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase215 resume %*
exit /b %errorlevel%
