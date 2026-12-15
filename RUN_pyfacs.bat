@echo off
rem PyFACS one-click launcher for Windows: double-click this file.
rem Creates .venv and installs dependencies on first run only.
cd /d "%~dp0" || exit /b 1
setlocal

set "PY="
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) else 1)" >nul 2>&1 && set "PY=python"
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V --version >nul 2>&1 && set "PY=py -%%V"
  )
)

if not defined PY (
  echo [ERROR] Python 3.10 to 3.12 was not found.
  echo Install it from https://www.python.org/downloads/ and tick
  echo "Add python.exe to PATH" during setup, then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :fail

if not exist ".venv\.pyfacs_031_ready" (
  echo Installing PyFACS - first run only, may take a few minutes...
  python -m pip install --upgrade pip
  python -m pip install -c constraints.txt -e .
  if errorlevel 1 goto :fail
  type nul > ".venv\.pyfacs_031_ready"
)

echo Starting PyFACS - your browser opens at http://localhost:8501
echo Close this window to stop the app.
pyfacs
set "APP_STATUS=%ERRORLEVEL%"
pause
exit /b %APP_STATUS%

:fail
echo [ERROR] Setup failed - see the messages above.
echo Manual install alternative: see README.md "Installation".
pause
exit /b 1
