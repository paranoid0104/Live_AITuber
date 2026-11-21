# Start Style-Bert-VITS2 in a new window and wait until it answers.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start-sbv2.ps1 -Path D:\Style-Bert-VITS2
param(
    [Parameter(Mandatory = $true)][string]$Path,
    [int]$Port = 5000
)
$ErrorActionPreference = 'Stop'
$sbv2 = (Resolve-Path -LiteralPath $Path).Path
$py = Join-Path $sbv2 'venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw "venv not found. Run scripts\setup-sbv2.bat first." }

Start-Process -FilePath $py -ArgumentList 'server_fastapi.py' -WorkingDirectory $sbv2
$url = "http://127.0.0.1:$Port/models/info"
for ($t = 0; $t -lt 180; $t += 3) {
    try {
        Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3 | Out-Null
        Write-Host "Style-Bert-VITS2 is up: $url"
        exit 0
    } catch { Start-Sleep -Seconds 3 }
}
throw "Style-Bert-VITS2 did not answer on $url within 180 s. Check its window for errors."
