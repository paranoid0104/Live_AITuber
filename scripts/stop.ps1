# Stop everything started by start.ps1 (reads logs\*.pid; never kills by name).
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $root 'logs'
if (-not (Test-Path -LiteralPath $logs)) { Write-Host "No logs directory; nothing to stop."; exit 0 }
foreach ($f in Get-ChildItem -LiteralPath $logs -Filter '*.pid' -ErrorAction SilentlyContinue) {
    $lines = @(Get-Content -LiteralPath $f.FullName -ErrorAction SilentlyContinue)
    $proc = $null
    if ($lines.Count -ge 2 -and $lines[0] -match '^\d+$') { $proc = Get-Process -Id ([int]$lines[0]) -ErrorAction SilentlyContinue }
    $same = $false
    if ($proc) { try { $same = ($proc.StartTime.ToString('o') -eq $lines[1].Trim()) } catch { $same = $false } }
    if ($same) {
        Write-Host "Stopping $($f.BaseName) (PID $($lines[0]))"
        & taskkill /PID $lines[0] /T /F *> $null
    } else {
        Write-Host "Skipping $($f.BaseName): stale pid file (process gone or PID reused)"
    }
    Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
}
Write-Host "Stopped."
