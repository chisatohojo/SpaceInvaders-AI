@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m phase29.watch --formation %*
if errorlevel 1 pause
