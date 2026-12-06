# Startar hela tvillingen i rätt ordning: det som redan kör lämnas i fred.
#   .\start_tvillingen.ps1            starta det som saknas och visa läget
#   .\start_tvillingen.ps1 -Status    bara visa läget
#   .\start_tvillingen.ps1 -Stoppa    stoppa tvillingens egna tjänster (inte LM Studio eller Home Assistant)
# Loggarna hamnar i %LOCALAPPDATA%\Tvillingen\loggar (utanför repot). Läget syns också på http://127.0.0.1:8790/halsa
param([switch]$Status, [switch]$Stoppa)

$ErrorActionPreference = 'Stop'
$ROT = $PSScriptRoot
$LOGG = Join-Path $env:LOCALAPPDATA 'Tvillingen\loggar'
New-Item -ItemType Directory -Force $LOGG | Out-Null

# namn, port, mapp, python, argument, miljö, matchning för -Stoppa
$TJANSTER = @(
    @{ Namn = 'Reranker (minnet)';      Port = 8799; Mapp = $ROT;                          Py = 'twin\voice\.venv\Scripts\python.exe';
       Arg = @('-u', 'brain\reranker_server.py');  Env = @{ HF_HUB_OFFLINE = '1'; RERANKER_ENHET = 'cpu' };  Match = 'reranker_server.py' },
    @{ Namn = 'Igenkänning (ansikte/röst)'; Port = 8792; Mapp = "$ROT\twin\voice";        Py = '.venv\Scripts\python.exe';
       Arg = @('-u', 'voice_server.py', '--bara-igenkanning'); Env = @{ HF_HUB_DISABLE_SYMLINKS_WARNING = '1' }; Match = 'voice_server.py' },
    # Röst och ansikte i en och samma process (twin/gpu/tvilling_gpu.py, research/stacken-under-huven-2026-12-06.md):
    # Windows tidsdelar grafikkortet mellan processer, i en process körs de samtidigt. Samma portar som förut (8797, 8794).
    @{ Namn = 'Röst och ansikte (en process)'; Port = 8794; Mapp = "$ROT\twin\gpu";    Py = '.venv\Scripts\python.exe';
       Arg = @('-u', 'tvilling_gpu.py', '--minne', '12');
       Env = @{ HF_HUB_OFFLINE = '1'; HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True' };
       Match = 'tvilling_gpu.py|voice_server_vox.py|af_server.py' },
    @{ Namn = 'Appen';                  Port = 8790; Mapp = "$ROT\twin\app";               Py = '..\..\brain\.venv\Scripts\python.exe';
       Arg = @('-u', 'server.py');
       Env = @{ TWIN_FACE_URL = 'http://127.0.0.1:8794'; TWIN_TTS_URL = 'http://127.0.0.1:8797'; TWIN_HOST = '0.0.0.0' }; Match = '(?<![\w])server\.py' }
)

function Test-Port([int]$port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try { return $c.ConnectAsync('127.0.0.1', $port).Wait(400) -and $c.Connected } catch { return $false } finally { $c.Close() }
}

function Wait-Port([int]$port, [int]$sek) {
    $slut = (Get-Date).AddSeconds($sek)
    while ((Get-Date) -lt $slut) { if (Test-Port $port) { return $true }; Start-Sleep -Milliseconds 700 }
    return $false
}

function Show-Status {
    $rader = @(
        [pscustomobject]@{ Tjänst = 'LM Studio (hjärnan)'; Port = 1234; Läge = $(if (Test-Port 1234) { 'kör' } else { 'NERE' }) },
        [pscustomobject]@{ Tjänst = 'Home Assistant';      Port = 8123; Läge = $(if (Test-Port 8123) { 'kör' } else { 'NERE' }) }
    )
    foreach ($t in $TJANSTER) {
        $rader += [pscustomobject]@{ Tjänst = $t.Namn; Port = $t.Port; Läge = $(if (Test-Port $t.Port) { 'kör' } else { 'NERE' }) }
    }
    $rader | Format-Table -AutoSize | Out-Host
    $lms = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
    if ((Test-Path $lms) -and (Test-Port 1234)) {
        $ps = & $lms ps 2>$null | Out-String
        foreach ($m in 'robin-hjarna', 'robin-minne') {
            if ($ps -notmatch $m) { Write-Host "VARNING: modellen $m är inte laddad i LM Studio." -ForegroundColor Yellow }
        }
    }
}

if ($Status) { Show-Status; return }

if ($Stoppa) {
    foreach ($t in $TJANSTER) {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $t.Match } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue; Write-Host "stoppade $($t.Namn) ($($_.ProcessId))" }
    }
    return
}

# 1. LM Studio: servern startas om den inte kör (modellerna laddar LM Studio själv enligt sina inställningar)
if (-not (Test-Port 1234)) {
    $lms = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
    if (Test-Path $lms) { Write-Host 'Startar LM Studio-servern ...'; & $lms server start | Out-Null; [void](Wait-Port 1234 60) }
    else { Write-Host 'LM Studio hittades inte: starta det för hand.' -ForegroundColor Yellow }
}

# 2. Home Assistant i WSL (hemstyrningen)
if (-not (Test-Port 8123)) {
    Write-Host 'Startar Home Assistant i WSL ...'
    Start-Process wsl.exe -WindowStyle Hidden -ArgumentList @('-d', 'Ubuntu-24.04', '-u', 'root', '--', 'bash', '-lc',
        "'cd /srv/hass && . venv/bin/activate && exec hass -c /srv/hass/config'") `
        -RedirectStandardOutput "$LOGG\hass.log" -RedirectStandardError "$LOGG\hass.err.log"
}

# 3. Tvillingens tjänster, appen sist (den behöver de andra)
foreach ($t in $TJANSTER) {
    if (Test-Port $t.Port) { Write-Host "$($t.Namn): kör redan"; continue }
    $py = Join-Path $t.Mapp $t.Py
    if (-not (Test-Path $py)) { Write-Host "$($t.Namn): hittar inte $py" -ForegroundColor Yellow; continue }
    $spara = @{}
    foreach ($k in $t.Env.Keys) { $spara[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $t.Env[$k]) }
    $env:PYTHONIOENCODING = 'utf-8'
    $fil = ($t.Namn -replace '[^\wåäöÅÄÖ]+', '_').Trim('_')
    Write-Host "Startar $($t.Namn) ..."
    Start-Process $py -WorkingDirectory $t.Mapp -WindowStyle Hidden -ArgumentList $t.Arg `
        -RedirectStandardOutput "$LOGG\$fil.log" -RedirectStandardError "$LOGG\$fil.err.log"
    foreach ($k in $spara.Keys) { [Environment]::SetEnvironmentVariable($k, $spara[$k]) }
    if (-not (Wait-Port $t.Port 420)) { Write-Host "$($t.Namn) svarar inte efter 7 minuter: se $LOGG\$fil.err.log" -ForegroundColor Red }
}

Show-Status
Write-Host "Loggar: $LOGG"
Write-Host 'Tvillingen: http://127.0.0.1:8790   Läget: http://127.0.0.1:8790/halsa'
