# One-time setup: create venvs, install packages, install frontend deps, create .env.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "FAILED: $what (exit code $LASTEXITCODE)" }
}

foreach ($part in @('brain', 'face-react', 'chat-reader')) {
    $dir = Join-Path $root $part
    $venv = Join-Path $dir '.venv'
    $py = Join-Path $venv 'Scripts\python.exe'
    $req = Join-Path $dir 'requirements.txt'
    if (-not (Test-Path -LiteralPath $py)) {
        Write-Host "[$part] creating venv (Python 3.11)"
        Invoke-Checked "py -3.11 -m venv ($part)" { py -3.11 -m venv "$venv" }
    }
    Write-Host "[$part] installing requirements (this can take a while)"
    Invoke-Checked "pip upgrade ($part)" { & "$py" -m pip install --upgrade pip }
    if ($part -eq 'face-react') {
        # CUDA build must come from the primary index; an extra index loses to PyPI's CPU wheel.
        Invoke-Checked "pip install torch ($part)" { & "$py" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 }
    }
    Invoke-Checked "pip install ($part)" { & "$py" -m pip install -r "$req" }
    if ($part -eq 'face-react') {
        & "$py" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "WARNING: torch cannot use CUDA in face-react/.venv. Update the NVIDIA driver (it must support CUDA 12.8) and re-run setup."
        }
    }
}

$front = Join-Path $root 'frontend'
Write-Host "[frontend] npm ci"
Push-Location -LiteralPath $front
try { Invoke-Checked 'npm ci' { npm ci } } finally { Pop-Location }

$envFile = Join-Path $root '.env'
$envExample = Join-Path $root '.env.example'
if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath $envExample -Destination $envFile
    Write-Host "Created .env from .env.example. Open it and set at least one provider API key."
} else {
    Write-Host ".env already exists; left unchanged."
}
Write-Host "Setup finished. Next: install a voice engine, Style-Bert-VITS2 or Irodori-TTS (see README), then scripts\start.bat"
