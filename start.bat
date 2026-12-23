@echo off
setlocal
cd /d "%~dp0"
title ClipEngine

rem ---- find a Python 3.10-3.12 interpreter (faster-whisper / mediapipe wheels) ----
set "PY="
if exist ".venv\Scripts\python.exe" goto :venv_ready
for %%V in (3.11 3.12 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo [setup] Python 3.10-3.12 is required. Install 3.11 from https://www.python.org/downloads/ and rerun.
  pause
  exit /b 1
)
echo [setup] creating virtual environment with %PY% ...
%PY% -m venv .venv || (echo [setup] venv creation failed & pause & exit /b 1)

:venv_ready
".venv\Scripts\python.exe" scripts\bootstrap.py || (echo [setup] setup failed & pause & exit /b 1)

set CLIPENGINE_OPEN=1
".venv\Scripts\python.exe" main.py serve
pause
