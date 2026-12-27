@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto deps
py -3.12 -m venv .venv
if not errorlevel 1 goto deps
python -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)" || goto needpython
python -m venv .venv || goto error
:deps
if exist ".venv\ready-v1" goto launch
"%PY%" -m pip install --only-binary=:all: -r requirements.txt || goto error
echo ok>".venv\ready-v1"
:launch
"%PY%" watch.py %*
if errorlevel 1 goto error
exit /b 0
:needpython
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/
:error
echo Setup or playback failed. See above for details.
pause
exit /b 1
