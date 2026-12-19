# Start Style-Bert-VITS2 (unless already running) -> brain -> TTS bridge (SBV2 or Irodori-TTS) -> face-react -> chat-reader (optional) -> frontend.
# Usage: scripts\start.ps1 [-Character <character.yaml>] [-Video <id or url>] [-Gpu 0] [-Tts style_bert|irodori] [-WaitSec 120]
# Without -Tts, TTS_ENGINE in .env is used (default: style_bert).
# Without -Video, YOUTUBE_CHANNEL in .env (if set) is used for the live chat.
param(
    [string]$Character = '',
    [string]$Video = '',
    [int]$Gpu = 0,
    [string]$Tts = '',
    [int]$WaitSec = 120
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Character) { $Character = Join-Path $root 'character.yaml' }
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Q([string]$s) { return '"' + $s + '"' }

function Test-Port([int]$port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $c.BeginConnect('127.0.0.1', $port, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne(500)) { return $false }
        $c.EndConnect($iar)
        return $true
    } catch { return $false } finally { $c.Close() }
}

function Test-Http([string]$url) {
    try {
        $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

$script:started = @()

# A pid file is two lines: PID, then start time (round-trip format). It is trusted only if a process with
# that PID exists and has the same start time (a PID may be reused after a reboot).
function Test-PidFile([string]$file) {
    $lines = @(Get-Content -LiteralPath $file -ErrorAction SilentlyContinue)
    if ($lines.Count -lt 2 -or $lines[0] -notmatch '^\d+$') { return $false }
    $proc = Get-Process -Id ([int]$lines[0]) -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    try { return ($proc.StartTime.ToString('o') -eq $lines[1].Trim()) } catch { return $false }
}

function Stop-All {
    $ErrorActionPreference = 'Continue'
    foreach ($p in $script:started) {
        & taskkill /PID $p.Id /T /F *> $null
        Remove-Item -LiteralPath (Join-Path $logs ($p.Name + '.pid')) -Force -ErrorAction SilentlyContinue
    }
}

function Fail([string]$msg) {
    Write-Host "ERROR: $msg"
    Stop-All
    exit 1
}

function Start-Part([string]$name, [string]$exe, [string]$argLine, [string]$workDir, [scriptblock]$ready, [int]$wait = $WaitSec) {
    $out = Join-Path $logs ($name + '.log')
    $err = Join-Path $logs ($name + '.err.log')
    Write-Host "Starting $name ..."
    $p = Start-Process -FilePath $exe -ArgumentList $argLine -WorkingDirectory $workDir `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $script:started += [pscustomobject]@{ Name = $name; Id = $p.Id }
    $startedAt = ''
    try { $startedAt = $p.StartTime.ToString('o') } catch { Fail "$name exited right after start. See $out and $err" }
    Set-Content -LiteralPath (Join-Path $logs ($name + '.pid')) -Value @($p.Id, $startedAt)
    $deadline = (Get-Date).AddSeconds($wait)
    while ((Get-Date) -lt $deadline) {
        if ($p.HasExited) { Fail "$name exited early. See $out and $err" }
        if (& $ready) { Write-Host "  $name is up (PID $($p.Id))"; return }
        Start-Sleep -Seconds 1
    }
    Fail "$name did not become ready within $wait s. See $out and $err"
}

# --- preflight ---------------------------------------------------------
# Remove stale pid files (PID gone or reused by an unrelated process); never kill from them.
foreach ($f in Get-ChildItem -LiteralPath $logs -Filter '*.pid' -ErrorAction SilentlyContinue) {
    if (-not (Test-PidFile $f.FullName)) { Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue }
}
$envFile = Join-Path $root '.env'
if (-not (Test-Path -LiteralPath $envFile)) { Fail ".env not found. Run scripts\setup.bat and set an API key." }
$envVars = @{}
foreach ($line in Get-Content -LiteralPath $envFile -Encoding UTF8) {
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
        $v = $Matches[2].Trim('"').Trim("'")
        if ($v) { $envVars[$Matches[1]] = $v }
    }
}
$providerKeys = @('OPENROUTER_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'XAI_API_KEY', 'SAKURA_AI_API_KEY', 'LMSTUDIO_API_KEY')
if (-not ($providerKeys | Where-Object { $envVars.ContainsKey($_) })) {
    Fail ".env has no provider API key. Set one of: $($providerKeys -join ', ')"
}
if (-not (Test-Path -LiteralPath $Character)) { Fail "character file not found: $Character" }
$Character = (Resolve-Path -LiteralPath $Character).Path

foreach ($port in 8765, 7861, 5003, 5173) {
    if (Test-Port $port) { Fail "port $port is already in use. Stop the other process (or run scripts\stop.bat)." }
}
if (-not $Tts) { $Tts = $envVars['TTS_ENGINE'] }
if (-not $Tts) { $Tts = 'style_bert' }
$Tts = $Tts.ToLowerInvariant()
if ($Tts -notin 'style_bert', 'irodori') { Fail "unknown voice engine: $Tts (use style_bert or irodori for -Tts / TTS_ENGINE)" }
$irodoriPy = ''
if ($Tts -eq 'irodori') {
    $irodoriDir = $envVars['IRODORI_TTS_PATH']
    if (-not $irodoriDir) { Fail "IRODORI_TTS_PATH is not set in .env. Run scripts\setup-irodori.bat (see README)." }
    if (-not [System.IO.Path]::IsPathRooted($irodoriDir)) { $irodoriDir = Join-Path $root $irodoriDir }
    $irodoriPy = Join-Path $irodoriDir '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $irodoriPy)) { Fail "Irodori-TTS venv not found: $irodoriPy. Run scripts\setup-irodori.bat $irodoriDir" }
    $irodoriGpu = $envVars['IRODORI_GPU']
    if (-not $irodoriGpu) { $irodoriGpu = "$Gpu" }
}
# Style-Bert-VITS2: reuse one already answering on 5000, otherwise start it from STYLE_BERT_VITS2_PATH (.env).
$sbv2Py = ''
if ($Tts -eq 'style_bert' -and -not (Test-Port 5000)) {
    $sbv2Dir = $envVars['STYLE_BERT_VITS2_PATH']
    if (-not $sbv2Dir) { Fail "Style-Bert-VITS2 is not answering on 127.0.0.1:5000 and STYLE_BERT_VITS2_PATH is not set in .env. Run scripts\setup-sbv2.bat (see README)." }
    if (-not [System.IO.Path]::IsPathRooted($sbv2Dir)) { $sbv2Dir = Join-Path $root $sbv2Dir }
    $sbv2Py = Join-Path $sbv2Dir 'venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $sbv2Py)) { Fail "Style-Bert-VITS2 venv not found: $sbv2Py. Run scripts\setup-sbv2.bat $sbv2Dir" }
}

$brainPy = Join-Path $root 'brain\.venv\Scripts\python.exe'
$facePy = Join-Path $root 'face-react\.venv\Scripts\python.exe'
$readerPy = Join-Path $root 'chat-reader\.venv\Scripts\python.exe'
foreach ($p in @($brainPy, $facePy)) { if (-not (Test-Path -LiteralPath $p)) { Fail "venv missing: $p. Run scripts\setup.bat" } }

# voice.model / voice.speaker_id from character.yaml (parsed by PyYAML in the brain venv)
$pyCode = "import sys,yaml; d=yaml.safe_load(open(sys.argv[1],encoding='utf-8')); v=d.get('voice') or {}; print(v.get('model','')); print(v.get('speaker_id',0))"
$env:PYTHONUTF8 = '1'
$voiceInfo = @(& $brainPy -c $pyCode $Character)
if ($LASTEXITCODE -ne 0 -or $voiceInfo.Count -lt 2 -or -not $voiceInfo[0]) { Fail "could not read voice.model from $Character" }

# --- environment inherited by the children ----------------------------
foreach ($k in $envVars.Keys) { Set-Item -LiteralPath "Env:$k" -Value $envVars[$k] }
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:STYLE_BERT_MODEL_NAME = [string]$voiceInfo[0]
$env:STYLE_BERT_SPEAKER_ID = [string]$voiceInfo[1]
$env:STYLE_BERT_VITS2_URL = 'http://127.0.0.1:5000'
$env:TTS_ENGINE = $Tts
$env:BRAIN_URL = 'http://127.0.0.1:8765'
$env:BRAIN_EMOTION_URL = 'http://127.0.0.1:8765/api/emotion'

# --- start in order ----------------------------------------------------
if ($sbv2Py) {
    # Loading the BERT and voice models can take longer than the other parts.
    Start-Part 'style-bert-vits2' $sbv2Py 'server_fastapi.py' $sbv2Dir `
        { Test-Http 'http://127.0.0.1:5000/models/info' } ([Math]::Max($WaitSec, 300))
}

Start-Part 'brain' $brainPy ("-m brain --character " + (Q $Character) + " --port 8765") $root `
    { Test-Http 'http://127.0.0.1:8765/api/health' }

$faceDir = Join-Path $root 'face-react'
if ($irodoriPy) {
    # Only this child is pinned to the voice GPU.
    $visible = $env:CUDA_VISIBLE_DEVICES
    $env:CUDA_VISIBLE_DEVICES = $irodoriGpu
    Start-Part 'tts-bridge' $irodoriPy ((Q (Join-Path $faceDir 'irodori_tts_bridge.py')) + " --character " + (Q $Character) + " --irodori " + (Q $irodoriDir.TrimEnd('\'))) $faceDir `
        { Test-Http 'http://127.0.0.1:5003/health' } ([Math]::Max($WaitSec, 300))
    $env:CUDA_VISIBLE_DEVICES = $visible
} else {
    Start-Part 'tts-bridge' $facePy (Q (Join-Path $faceDir 'style_bert_vits2_bridge.py')) $faceDir `
        { Test-Port 5003 }
}

Start-Part 'face-react' $facePy ("chatbot_api.py --character " + (Q $Character) + " --port 7861 --gpu_index $Gpu --use_tensorrt_hybrid") $faceDir `
    { Test-Http 'http://127.0.0.1:7861/health' }

# The frontend shows the newest comment and the pending conversation when it opens: drop the previous run's.
foreach ($f in 'chat-reader\output\latest_comment.json', 'frontend\tmp\current-session.json') {
    Remove-Item -LiteralPath (Join-Path $root $f) -Force -ErrorAction SilentlyContinue
}
if (-not $Video) { $Video = $envVars['YOUTUBE_CHANNEL'] }
if ($Video) {
    if (-not (Test-Path -LiteralPath $readerPy)) { Fail "venv missing: $readerPy. Run scripts\setup.bat" }
    if (-not $envVars.ContainsKey('YOUTUBE_API_KEY')) { Fail "YOUTUBE_API_KEY is not set in .env (needed for -Video)." }
    $readerDir = Join-Path $root 'chat-reader'
    Start-Part 'chat-reader' $readerPy ("youtube_chat_reader.py " + (Q $Video)) $readerDir `
        { $true }
}

Start-Part 'frontend' 'cmd.exe' '/c npm run dev -- --host 127.0.0.1' (Join-Path $root 'frontend') `
    { Test-Port 5173 }

Write-Host ""
Write-Host "All started. Open http://127.0.0.1:5173"
Write-Host "OBS browser source: http://127.0.0.1:5173/?canvasWindow=1"
Write-Host "Logs: $logs   Stop with scripts\stop.bat"
