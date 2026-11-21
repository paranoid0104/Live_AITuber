# Prepare an upstream Style-Bert-VITS2 checkout: venv, requirements, CUDA torch, models, config port.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup-sbv2.ps1 -Path D:\Style-Bert-VITS2 [-Port 5000]
param(
    [Parameter(Mandatory = $true)][string]$Path,
    [int]$Port = 5000
)
$ErrorActionPreference = 'Stop'

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "FAILED: $what (exit code $LASTEXITCODE)" }
}

if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
    throw "Folder not found: $Path . Clone Style-Bert-VITS2 there first."
}
$sbv2 = (Resolve-Path -LiteralPath $Path).Path
foreach ($f in @('initialize.py', 'server_fastapi.py', 'requirements-infer.txt', 'default_config.yml')) {
    if (-not (Test-Path -LiteralPath (Join-Path $sbv2 $f))) {
        throw "Not a Style-Bert-VITS2 folder: $f is missing in $sbv2"
    }
}

$venv = Join-Path $sbv2 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    & py -3.10 --version 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.10 (py -3.10) was not found. Install Python 3.10 from https://www.python.org/ and re-run."
    }
    Write-Host "[sbv2] creating venv (Python 3.10)"
    Invoke-Checked "py -3.10 -m venv" { py -3.10 -m venv "$venv" }
}

Push-Location -LiteralPath $sbv2
try {
    Invoke-Checked "pip upgrade" { & "$py" -m pip install --upgrade pip }

    # Upstream pins torch<2.4, which has no kernels for RTX 50-series. Install a CUDA 12.8 build first.
    Write-Host "[sbv2] installing CUDA 12.8 torch (several GB)"
    Invoke-Checked "pip install torch (cu128)" { & "$py" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }

    # requirements-infer.txt (no training-only deps such as faster-whisper/av), minus the torch pins.
    $req = Join-Path $sbv2 'requirements-infer.txt'
    $filtered = Join-Path $env:TEMP 'sbv2-requirements-infer-filtered.txt'
    try {
        # transformers 5.x loads the Japanese DeBERTa as float16 and /voice fails with a Half/float mismatch, so cap at <5.
        $keep = [System.IO.File]::ReadAllLines($req) | Where-Object { $_ -notmatch '^\s*(torch|torchaudio)\b' } | ForEach-Object {
            if ($_ -match '^\s*transformers\s*$') { 'transformers<5' }
            elseif ($_ -match '^\s*transformers\s*[<>=!~]' -and $_ -notmatch '<') { $_.TrimEnd() + ',<5' }
            else { $_ }
        }
        [System.IO.File]::WriteAllLines($filtered, [string[]]$keep, (New-Object System.Text.UTF8Encoding($false)))
        Write-Host "[sbv2] installing requirements-infer.txt (this can take a while)"
        Invoke-Checked "pip install -r requirements-infer.txt" { & "$py" -m pip install -r "$filtered" }
    } finally {
        Remove-Item -LiteralPath $filtered -Force -ErrorAction SilentlyContinue
    }
    & "$py" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARNING: torch cannot use CUDA in the SBV2 venv. Update the NVIDIA driver (CUDA 12.8 capable). Continuing; SBV2 will run on CPU."
    }

    Write-Host "[sbv2] downloading models (initialize.py --only_infer)"
    Invoke-Checked "initialize.py --only_infer" { & "$py" initialize.py --only_infer }
} finally {
    Pop-Location
}

# Set server.port in config.yml with a line edit (keeps comments).
$cfg = Join-Path $sbv2 'config.yml'
if (-not (Test-Path -LiteralPath $cfg)) {
    Copy-Item -LiteralPath (Join-Path $sbv2 'default_config.yml') -Destination $cfg
}
$lines = [System.IO.File]::ReadAllLines($cfg)
$inServer = $false
$done = $false
for ($i = 0; $i -lt $lines.Length; $i++) {
    $l = $lines[$i]
    if ($l -match '^server:') { $inServer = $true; continue }
    if ($inServer -and $l -match '^\S' -and $l -notmatch '^#') { break }
    if ($inServer -and $l -match '^\s+port:\s*\d+') {
        $lines[$i] = $l -replace '(port:\s*)\d+', ('${1}' + $Port)
        $done = $true
        break
    }
}
if (-not $done) { throw "Could not find 'port:' under 'server:' in $cfg . Edit it by hand." }
[System.IO.File]::WriteAllLines($cfg, $lines, (New-Object System.Text.UTF8Encoding($false)))
$check = (Get-Content -LiteralPath $cfg -Encoding UTF8) -join "`n"
if ($check -notmatch "(?ms)^server:.*?^\s+port:\s*$Port\b") { throw "Verification failed: port $Port not found in $cfg" }
Write-Host "[sbv2] config.yml server.port = $Port"

# Record the folder in .env so start.bat can start Style-Bert-VITS2 too.
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root '.env'
if (-not (Test-Path -LiteralPath $envFile)) { Copy-Item -LiteralPath (Join-Path $root '.env.example') -Destination $envFile }
$envLines = @([System.IO.File]::ReadAllLines($envFile) | Where-Object { $_ -notmatch '^\s*STYLE_BERT_VITS2_PATH\s*=' })
$envLines += "STYLE_BERT_VITS2_PATH=$sbv2"
[System.IO.File]::WriteAllLines($envFile, [string[]]$envLines, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "[sbv2] .env STYLE_BERT_VITS2_PATH = $sbv2"

Write-Host ""
Write-Host "Setup finished. scripts\start.bat now starts Style-Bert-VITS2 as well (127.0.0.1:$Port)."
