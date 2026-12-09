# Startar hela tvillingen i rätt ordning: det som redan kör lämnas i fred.
#   .\start_tvillingen.ps1            starta det som saknas och visa läget
#   .\start_tvillingen.ps1 -Status    bara visa läget
#   .\start_tvillingen.ps1 -Stoppa    stoppa tvillingens egna tjänster och hjärnan (inte Home Assistant)
# Loggarna hamnar i %LOCALAPPDATA%\Tvillingen\loggar (utanför repot). Läget syns också på http://127.0.0.1:8790/halsa
#   .\start_tvillingen.ps1 -Hjarna fitq   Qwen4-35B-A3B FITQ i TensorFold som hjärna (standard: $env:TWIN_HJARNA, annars fitqdll)
#   .\start_tvillingen.ps1 -Hjarna fitqdll   samma FITQ-hjärna, men som tensorfold.dll i röstens och ansiktets process
#                                            (twin/gpu/fitq_hjarna.py): en CUDA-kontext, ingen tidsdelning
param([switch]$Status, [switch]$Stoppa,
      [ValidateSet('llama', 'fitq', 'fitqdll')][string]$Hjarna = $(if ($env:TWIN_HJARNA) { $env:TWIN_HJARNA } else { 'fitqdll' }))

$ErrorActionPreference = 'Stop'
$ROT = $PSScriptRoot
$LOGG = Join-Path $env:LOCALAPPDATA 'Tvillingen\loggar'
New-Item -ItemType Directory -Force $LOGG | Out-Null

# namn, port, mapp, python, argument, miljö, matchning för -Stoppa
$TJANSTER = @(
    @{ Namn = 'Reranker (minnet)';      Port = 8799; Mapp = $ROT;                          Py = 'twin\voice\.venv\Scripts\python.exe';
       Arg = @('-u', 'brain\reranker_server.py');  Env = @{ HF_HUB_OFFLINE = '1'; RERANKER_ENHET = 'cuda' };  Match = 'reranker_server.py' },
    @{ Namn = 'Igenkänning (ansikte/röst)'; Port = 8792; Mapp = "$ROT\twin\voice";        Py = '.venv\Scripts\python.exe';
       Arg = @('-u', 'voice_server.py', '--bara-igenkanning'); Env = @{ HF_HUB_DISABLE_SYMLINKS_WARNING = '1' }; Match = 'voice_server.py' },
    # Röst och ansikte i en och samma process (twin/gpu/tvilling_gpu.py, research/stacken-under-huven-2026-12-06.md):
    # Windows tidsdelar grafikkortet mellan processer, i en process körs de samtidigt. Samma portar som förut (8797, 8794).
    @{ Namn = 'Röst och ansikte (en process)'; Port = 8794; Mapp = "$ROT\twin\gpu";    Py = '.venv\Scripts\python.exe';
       Arg = @('-u', 'tvilling_gpu.py', '--minne', '12') + $(if ($Hjarna -eq 'fitqdll') { @('--hjarna-fitq') } else { @() });
       Env = @{ HF_HUB_OFFLINE = '1'; HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True' };
       Match = 'tvilling_gpu.py|voice_server_vox.py|af_server.py' },
    @{ Namn = 'Appen';                  Port = 8790; Mapp = "$ROT\twin\app";               Py = '..\..\brain\.venv\Scripts\python.exe';
       Arg = @('-u', 'server.py');
       Env = @{ TWIN_FACE_URL = 'http://127.0.0.1:8794'; TWIN_TTS_URL = 'http://127.0.0.1:8797'; TWIN_HOST = '0.0.0.0';
              ROBIN_HJARNAN_SER = '1' }; Match = '(?<![\w])server\.py' }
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
        [pscustomobject]@{ Tjänst = $(if (Get-Process tensorfold-native -ErrorAction SilentlyContinue) { 'Hjärnan (FITQ, TensorFold)' } elseif (Get-Process llama-server -ErrorAction SilentlyContinue) { 'Hjärnan (llama-server)' } else { 'Hjärnan (FITQ i röstens process)' }); Port = 1234; Läge = $(if (Test-Port 1234) { 'kör' } else { 'NERE' }) },
        [pscustomobject]@{ Tjänst = 'Home Assistant';      Port = 8123; Läge = $(if (Test-Port 8123) { 'kör' } else { 'NERE' }) }
    )
    foreach ($t in $TJANSTER) {
        $rader += [pscustomobject]@{ Tjänst = $t.Namn; Port = $t.Port; Läge = $(if (Test-Port $t.Port) { 'kör' } else { 'NERE' }) }
    }
    $rader | Format-Table -AutoSize | Out-Host
    try { $m = (Invoke-RestMethod -TimeoutSec 2 http://127.0.0.1:1234/v1/models).data.id } catch { $m = @() }
    if ($m -notcontains 'robin-hjarna') { Write-Host 'VARNING: hjärnan (robin-hjarna) svarar inte på 1234.' -ForegroundColor Yellow }
}

if ($Status) { Show-Status; return }

if ($Stoppa) {
    & (Join-Path $ROT 'brain\hjarnan.ps1') -Stoppa
    foreach ($t in $TJANSTER) {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $t.Match } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue; Write-Host "stoppade $($t.Namn) ($($_.ProcessId))" }
    }
    return
}

# 1. Hjärnan: egen llama-server på 1234 (brain\hjarnan.ps1). LM Studio används inte längre för tvillingen.
# Normal prioritet under uppstarten: med idle flyttade Windows ut hjärnans minne ur grafikkortet medan röst och
# ansikte startade (de tar mest minne då), och första frågan fick vänta tills det kom tillbaka. Idle sätts sist.
# Med fitqdll startar hjärnan i stället först i röstens och ansiktets process (steg 3).
if ($Hjarna -ne 'fitqdll') { & (Join-Path $ROT 'brain\hjarnan.ps1') -GpuKlass normal -Motor $Hjarna }
elseif ((Get-Process llama-server, tensorfold-native -ErrorAction SilentlyContinue)) {
    Write-Host 'Stoppar den fristående hjärnan (fitqdll kör hjärnan i röstens process)'; & (Join-Path $ROT 'brain\hjarnan.ps1') -Stoppa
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

# Hjärnan på idle först nu, när allt har startat (rösten och ansiktet före hjärnan på grafikkortet), och ett kort
# anrop så att allt den behöver ligger i grafikkortets minne före första frågan
if ($Hjarna -ne 'fitqdll') { & (Join-Path $ROT 'brain\hjarnan.ps1') -GpuKlass idle -Motor $Hjarna }
try {
    Invoke-RestMethod -TimeoutSec 60 -Method Post -ContentType 'application/json' http://127.0.0.1:1234/v1/chat/completions `
        -Body '{"model":"robin-hjarna","messages":[{"role":"user","content":"Hej"}],"max_tokens":4}' | Out-Null
} catch { }

Show-Status
Write-Host "Loggar: $LOGG"
Write-Host 'Tvillingen: http://127.0.0.1:8790   Läget: http://127.0.0.1:8790/halsa'
