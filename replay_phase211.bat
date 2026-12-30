@echo off
setlocal
cd /d "%~dp0"
set "arg=%~1"
if not defined arg set "arg=--"
if "%arg:~0,2%"=="--" (
  call "%~dp0replay.bat" research\phase211\replays\formal_highest.json %*
) else (
  call "%~dp0replay.bat" %*
)
exit /b %errorlevel%
