$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run setup.bat first to create the local environment.' }
& $projectPython -c "import importlib.util as u; import sys; sys.exit(any(u.find_spec(n) is None for n in ('streamlit','pennylane','torch','sklearn','pyarrow')))"
if ($LASTEXITCODE -ne 0) { throw 'Required packages are missing. Run setup.bat.' }
Write-Host 'Dashboard URL  http://localhost:8501'
& $projectPython -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
exit $LASTEXITCODE

