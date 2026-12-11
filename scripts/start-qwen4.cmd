@echo off
setlocal
rem ===================================================================
rem  Launch the Qwen4-35B-A3B service on 127.0.0.1:8087.
rem  Prereq: a Python venv with terminal/requirements.txt installed and
rem  activated (see docs/01-prerequisites.md), and the engine built
rem  (scripts/build-engine.cmd -> build/strata.exe) and the model prepared
rem  (scripts/download-model.py + docs/04-model-prep.md).
rem ===================================================================
set "REPO=%~dp0.."
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
set "PATH=%CUDA_BIN%;%PATH%"
set "PYTHONPATH=%REPO%\terminal"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"

if not exist "%REPO%\run" mkdir "%REPO%\run"
cd /d "%REPO%"

python -u -m serve.server --engine strata ^
  --config "%REPO%\config\qwen4.json" ^
  --host 127.0.0.1 --port 8087 --no-api-key ^
  --ready-file "%REPO%\run\ready.json"
exit /b %errorlevel%