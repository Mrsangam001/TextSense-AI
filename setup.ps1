param([string]$PythonExe)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv312\Scripts\python.exe'

function Test-Python312([string]$Exe, [string[]]$PrefixArgs = @()) {
    try {
        & $Exe @PrefixArgs -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8 else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

try {
    foreach ($folder in 'data','models','metrics','static\assets','tests') {
        New-Item -ItemType Directory -Force -Path $folder | Out-Null
    }
    if (Test-Path -LiteralPath '.venv312') {
        if (-not (Test-Python312 $venvPython)) {
            throw 'The existing .venv312 cannot run 64-bit Python 3.12. Rename that folder as a backup, then run setup again.'
        }
    } else {
        $candidates = @()
        if ($PythonExe) {
            $candidates += @{exe=$PythonExe; prefix=@()}
        } else {
            $candidates += @{exe='py'; prefix=@('-3.12')}
            foreach ($name in 'python3.12','python') { $candidates += @{exe=$name; prefix=@()} }
            foreach ($key in 'HKCU:\SOFTWARE\Python\PythonCore\3.12\InstallPath','HKLM:\SOFTWARE\Python\PythonCore\3.12\InstallPath') {
                if (Test-Path $key) {
                    $entry = Get-Item $key
                    $exe = $entry.GetValue('ExecutablePath')
                    if (-not $exe -and $entry.GetValue('')) { $exe = Join-Path $entry.GetValue('') 'python.exe' }
                    if ($exe) { $candidates += @{exe=$exe; prefix=@()} }
                }
            }
            $candidates += @{exe="$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"; prefix=@()}
        }
        $choice = $null
        foreach ($candidate in $candidates) {
            if (Test-Python312 $candidate.exe $candidate.prefix) { $choice = $candidate; break }
        }
        if (-not $choice) { throw '64-bit Python 3.12 was not found. Pass -PythonExe with the full path to your existing python.exe.' }
        $interpreter = $choice.exe
        $prefix = $choice.prefix
        & $interpreter @prefix -m venv .venv312
        if ($LASTEXITCODE -ne 0 -or -not (Test-Python312 $venvPython)) { throw 'Could not create a working .venv312 in this folder.' }
    }
    Write-Host "Using $venvPython"
    & $venvPython -m pip --disable-pip-version-check install --retries 0 --only-binary=:all: -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. See the pip error above and the offline wheel instructions in README.md.' }
    & $venvPython -c "import tensorflow as tf; import flask, keras, numpy, pandas, sklearn; print('TensorFlow', tf.__version__)"
    if ($LASTEXITCODE -ne 0) { throw 'Package import failed. Check the Windows runtime and troubleshooting instructions in README.md.' }
    Write-Host 'Setup complete. Run .\.venv312\Scripts\python.exe train_model.py --quick to train.'
} catch {
    [Console]::Error.WriteLine("Setup failed. " + $_.Exception.Message)
    exit 1
}
