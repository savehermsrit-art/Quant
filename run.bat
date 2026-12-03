@echo off
setlocal
cd /d "%~dp0"
set "QML_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%QML_PYTHON%" (
    echo Run setup.bat first to create the local environment.
    exit /b 1
)
"%QML_PYTHON%" -c "import importlib.util as u; import sys; sys.exit(any(u.find_spec(n) is None for n in ('streamlit','pennylane','torch','sklearn','pyarrow')))"
if errorlevel 1 (
    echo Required packages are missing. Run setup.bat.
    exit /b 1
)
echo Dashboard URL  http://localhost:8501
"%QML_PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
exit /b %ERRORLEVEL%

