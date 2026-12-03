$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$dependencyLock = Join-Path $PSScriptRoot 'requirements-lock.txt'
if (-not (Test-Path -LiteralPath $dependencyLock)) {
    $dependencyLock = Join-Path $PSScriptRoot 'requirements.txt'
}
if (-not (Test-Path -LiteralPath $projectPython)) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'Install Python 3.12 (64-bit) with the Windows Python launcher, then rerun setup.bat.'
    }
    & py -3.12 -c "import struct,sys; sys.exit(struct.calcsize('P') != 8)"
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 (64-bit) is required. Install it and rerun setup.bat.' }
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
& $projectPython -c "import struct,sys; sys.exit(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8)"
if ($LASTEXITCODE -ne 0) { throw 'The existing .venv needs Python 3.12 (64-bit).' }
& $projectPython -m pip --disable-pip-version-check install --timeout 60 -r $dependencyLock
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check connectivity and rerun setup.bat.' }
& $projectPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'The local dependency set is inconsistent.' }
& $projectPython -m src.cli verify
if ($LASTEXITCODE -ne 0) { throw 'The simulator or environment verification failed. See logs/qml-nids.log.' }

