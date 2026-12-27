@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  call replay.bat research\phase20\replays\highest.json
) else (
  call replay.bat %*
)
exit /b %errorlevel%
