@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto deps
py -3.12 -V >nul 2>&1
if errorlevel 1 goto local
py -3.12 -m venv .venv || exit /b 1
goto deps
:local
if not exist ".tools\bootstrap\tools\python.exe" (
  powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $dir='.tools\bootstrap'; New-Item -ItemType Directory -Force $dir | Out-Null; $zip=Join-Path $dir 'python.zip'; Invoke-WebRequest -UseBasicParsing https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg -OutFile $zip; if ((Get-FileHash $zip).Hash -ne '0EB85C2DFCCCCF1B17352DE4C397F69194035B7D37149EACC16F1147D93DE3B8') {throw 'Python archive hash mismatch'}; Expand-Archive -LiteralPath $zip -DestinationPath $dir -Force" || exit /b 1
)
".tools\bootstrap\tools\python.exe" -m venv .venv || exit /b 1
:deps
"%PY%" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt || exit /b 1
if /i "%~1"=="torch" (
  "%PY%" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu || exit /b 1
)
"%PY%" -m pip check || exit /b 1
echo ok>".venv\ready-phase1"
