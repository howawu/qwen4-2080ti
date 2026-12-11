@echo off
setlocal
title Qwen4 Switch
rem Use the Python from the active venv (see docs/01-prerequisites.md).
python -B -X utf8 -u "%~dp0toggle-qwen4.py" %*
set "QWEN4_SWITCH_EXIT=%ERRORLEVEL%"
if "%~1"=="" (
    echo.
    pause
)
exit /b %QWEN4_SWITCH_EXIT%
