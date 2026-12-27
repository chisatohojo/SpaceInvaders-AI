@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase22 train %*
exit /b %errorlevel%
