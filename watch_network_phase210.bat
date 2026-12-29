@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m phase29.watch --alpha %*
if errorlevel 1 pause
