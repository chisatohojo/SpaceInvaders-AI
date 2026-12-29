@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase29 evaluate %*
exit /b %errorlevel%
