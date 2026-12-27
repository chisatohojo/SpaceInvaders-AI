@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase21 resume %*
exit /b %errorlevel%
