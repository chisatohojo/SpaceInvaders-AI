@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m phase212 resume %*
exit /b %errorlevel%
