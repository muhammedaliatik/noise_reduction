$projectRoot = Split-Path -Parent $PSScriptRoot
$localPython = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'
$venvPython = Join-Path $projectRoot '.venv/Scripts/python.exe'

if ($env:SONICLAB_PYTHON) {
    $python = $env:SONICLAB_PYTHON
} elseif (Test-Path -LiteralPath $venvPython) {
    $python = $venvPython
} elseif (Test-Path -LiteralPath $localPython) {
    $python = $localPython
} else {
    $python = 'python'
}

Push-Location $projectRoot
try {
    & $python 'web/model_weights.py'
    if ($LASTEXITCODE -ne 0) {
        Write-Warning 'Bazi checkpoint dosyalari indirilemedi. Mevcut modellerle uygulama aciliyor.'
    }
    & $python 'web/app.py'
} finally {
    Pop-Location
}
