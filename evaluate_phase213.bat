@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase213 evaluate %*
exit /b %errorlevel%
