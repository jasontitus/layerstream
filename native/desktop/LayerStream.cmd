@echo off
setlocal
set "PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if "%~1"=="" (
  "%PYTHON%" -m layerstream.native_worker run
) else (
  "%PYTHON%" -m layerstream.native_worker %*
)
