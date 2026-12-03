@echo off
setlocal
cd /d "%~dp0"
set "QML_PYTHON=%CD%\.venv\Scripts\python.exe"
set "QML_REQUIREMENTS=requirements-lock.txt"
if not exist "%QML_REQUIREMENTS%" set "QML_REQUIREMENTS=requirements.txt"
if exist "%QML_PYTHON%" goto install
where py >nul 2>&1
if errorlevel 1 goto python_required
py -3.12 -c "import struct,sys; sys.exit(struct.calcsize('P') != 8)"
if errorlevel 1 goto python_required
py -3.12 -m venv .venv
if errorlevel 1 exit /b 1
:install
"%QML_PYTHON%" -c "import struct,sys; sys.exit(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8)"
if errorlevel 1 (
    echo The existing .venv needs Python 3.12 64-bit.
    exit /b 1
)
"%QML_PYTHON%" -m pip --disable-pip-version-check install --timeout 60 -r "%QML_REQUIREMENTS%"
if errorlevel 1 exit /b 1
"%QML_PYTHON%" -m pip check
if errorlevel 1 exit /b 1
"%QML_PYTHON%" -m src.cli verify
exit /b %ERRORLEVEL%
:python_required
echo Install Python 3.12 64-bit with the Windows Python launcher and rerun setup.bat.
exit /b 1

