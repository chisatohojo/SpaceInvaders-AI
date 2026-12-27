@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\ready-phase1" call "%~dp0setup.bat"
if not exist ".venv\ready-phase1" exit /b 1
set "PY=.venv-cuda\Scripts\python.exe"
if not exist "%PY%" (
  ".venv\Scripts\python.exe" -m venv .venv-cuda || exit /b 1
)
"%PY%" -m pip install --only-binary=:all: --disable-pip-version-check -r requirements.txt || exit /b 1
"%PY%" -m pip install --no-cache-dir --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 || exit /b 1
"%PY%" -m pip check || exit /b 1
"%PY%" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name()); print(torch.ones(2,device='cuda').sum().item())"
exit /b %errorlevel%
