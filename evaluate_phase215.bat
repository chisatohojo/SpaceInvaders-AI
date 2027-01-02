@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase215 evaluate %*
exit /b %errorlevel%
