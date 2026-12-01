$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv312\Scripts\python.exe'
try {
    if (-not (Test-Path -LiteralPath $venvPython)) { throw 'Missing .venv312. Run setup.ps1 first.' }
    & $venvPython -c "import flask"
    if ($LASTEXITCODE -ne 0) { throw 'Flask could not be imported. Run setup.ps1 and inspect any installation errors.' }
    Write-Host 'Open http://127.0.0.1:5000/ in your browser. Press Ctrl+C to stop.'
    & $venvPython app.py
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine("Startup failed. " + $_.Exception.Message)
    exit 1
}
