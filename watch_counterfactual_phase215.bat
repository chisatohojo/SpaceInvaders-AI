@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m phase215.viewer --compare %*
exit /b %errorlevel%
