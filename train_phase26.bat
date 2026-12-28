@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase26 train %*
exit /b %errorlevel%
