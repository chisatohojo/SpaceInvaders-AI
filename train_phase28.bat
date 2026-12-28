@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase28 train %*
exit /b %errorlevel%
