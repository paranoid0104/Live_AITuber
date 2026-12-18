# Prepare an upstream Irodori-TTS checkout: venv (uv), models, .env.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup-irodori.ps1 -Path D:\Irodori-TTS
param(
    [Parameter(Mandatory = $true)][string]$Path
)
$ErrorActionPreference = 'Stop'

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "FAILED: $what (exit code $LASTEXITCODE)" }
}

if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
    throw "Folder not found: $Path . Clone Irodori-TTS there first."
}
$irodori = (Resolve-Path -LiteralPath $Path).Path
foreach ($f in @('infer.py', 'pyproject.toml', 'irodori_tts\inference_runtime.py')) {
    if (-not (Test-Path -LiteralPath (Join-Path $irodori $f))) {
        throw "Not an Irodori-TTS folder: $f is missing in $irodori"
    }
}

$py = Join-Path $irodori '.venv\Scripts\python.exe'
Push-Location -LiteralPath $irodori
try {
    # Keep a venv that already exists: uv sync would remove packages the user added to it.
    if (-not (Test-Path -LiteralPath $py)) {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw "uv was not found. Install it (winget install astral-sh.uv), open a new window and re-run."
        }
        Write-Host "[irodori] uv sync --extra cu128 (several GB)"
        Invoke-Checked "uv sync" { uv sync --extra cu128 }
    }
    & "$py" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARNING: torch cannot use CUDA in the Irodori-TTS venv. Update the NVIDIA driver (CUDA 12.8 capable). It would run on the CPU, which is too slow for streaming."
    }
    # Downloads the weights (about 4 GB) so that the first start.bat does not time out, and proves that it speaks.
    Write-Host "[irodori] downloading models and making a test sentence"
    $env:PYTHONUTF8 = '1'
    $wav = Join-Path $env:TEMP 'irodori-setup-test.wav'
    Invoke-Checked "infer.py" { & "$py" infer.py --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small --no-ref --text "test" --output-wav "$wav" }
    Remove-Item -LiteralPath $wav -Force -ErrorAction SilentlyContinue
} finally {
    Pop-Location
}

# Record the folder and the engine in .env for start.bat.
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root '.env'
if (-not (Test-Path -LiteralPath $envFile)) { Copy-Item -LiteralPath (Join-Path $root '.env.example') -Destination $envFile }
$envLines = @([System.IO.File]::ReadAllLines($envFile) | Where-Object { $_ -notmatch '^\s*(IRODORI_TTS_PATH|TTS_ENGINE)\s*=' })
$envLines += "IRODORI_TTS_PATH=$irodori"
$envLines += "TTS_ENGINE=irodori"
[System.IO.File]::WriteAllLines($envFile, [string[]]$envLines, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "[irodori] .env IRODORI_TTS_PATH = $irodori"
Write-Host "[irodori] .env TTS_ENGINE = irodori"

Write-Host ""
Write-Host "Setup finished. scripts\start.bat now speaks with Irodori-TTS."
Write-Host "To go back to Style-Bert-VITS2, set TTS_ENGINE=style_bert in .env (or use start.bat -Tts style_bert once)."
