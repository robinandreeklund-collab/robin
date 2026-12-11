# Startar hela tvillingen i rätt ordning: det som redan kör lämnas i fred.
#   .\start_tvillingen.ps1            starta det som saknas och visa läget
#   .\start_tvillingen.ps1 -Status    bara visa läget
#   .\start_tvillingen.ps1 -Stoppa    stoppa tvillingens egna tjänster och hjärnan (inte Home Assistant)
# Loggarna hamnar i %LOCALAPPDATA%\Tvillingen\loggar (utanför repot). Läget syns också på http://127.0.0.1:8790/halsa
#   .\start_tvillingen.ps1 -Hjarna fitq   Qwen 3.5 9B FITQ 5.0 bpw i TensorFold som hjärna (standard; -Hjarna llama eller $env:TWIN_HJARNA = 'llama' ger Q8_0 i llama.cpp)
#   .\start_tvillingen.ps1 -Hjarna fitqdll   samma FITQ-hjärna, men som tensorfold.dll i röstens och ansiktets process (låste sig i prov 2026-12-10, använd inte i drift)
#                                            (twin/gpu/fitq_hjarna.py): en CUDA-kontext, ingen tidsdelning
#   .\byt_uppskalning.ps1 gammal | ultra     byt ansiktets uppskalning och starta om bara röst och ansikte (valet sparas)
param([switch]$Status, [switch]$Stoppa,
      [ValidateSet('llama', 'fitq', 'fitqdll')][string]$Hjarna = $(if ($env:TWIN_HJARNA) { $env:TWIN_HJARNA } else { 'fitq' }))

$ErrorActionPreference = 'Stop'
$ROT = $PSScriptRoot
$LOGG = Join-Path $env:LOCALAPPDATA 'Tvillingen\loggar'
New-Item -ItemType Directory -Force $LOGG | Out-Null

# Snabba svar (2026-12-10, README.md): från sista ordet till ljud 1,27 -> cirka 0,6 s i median. Varje del har en egen växel;
# det som redan är satt i miljön gäller, och TWIN_SNABBA_SVAR=0 stänger av alla på en gång.
$SNABBA = @{ TWIN_STROM = '1'; TWIN_STROM_STEG = '0.1'         # taltolken skriver medan du pratar (twin/asr)
             TWIN_FORE = '1'; TWIN_FORE_STABIL = '0'           # svar och röst börjar innan du pratat klart
             TWIN_SNABB = '1'                                  # hela frågor avslutas efter 96 ms tystnad
             AF_FORSTA_ALLA = '1'                              # ansiktet börjar på 0,44 s ljud
             TWIN_FORLAS = '1'; TWIN_HALL_MS = '400' }         # hjärnan läser i förväg och vilar när rösten börjar (bara FITQ)
foreach ($k in $SNABBA.Keys) {
    if ($env:TWIN_SNABBA_SVAR -eq '0' -or ($Hjarna -eq 'llama' -and $k -in 'TWIN_FORLAS', 'TWIN_HALL_MS')) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    elseif (-not [Environment]::GetEnvironmentVariable($k)) { Set-Item "Env:$k" $SNABBA[$k] }
}
# Ansiktet (2026-12-11, Robin: "så som standard kör vi 5block och med nvidia upscaling som grund"): 5 bilder per
# block med den tränade 5-block-eleven (munnen börjar 0,4 s tidigare) och NVIDIA:s uppskalning ULTRA i stället för
# fotots detaljer och Real-ESRGAN (twin/avatarforcing/README.md). Det som redan är satt i miljön gäller; tillbaka till
# det gamla: $env:AF_BLOCK = '10'; $env:AF_VSR = '0' före start, eller TWIN_ANSIKTE_GAMMALT=1 för båda.
# Uppskalningen väljs med byt_uppskalning.ps1 (gammal = Real-ESRGAN och fotots detaljer, ultra = NVIDIA), sparat i
# twin\private\uppskalning.txt. Robin 2026-12-11: "Vi sparar båda ... jag vill lätt kunna byta till den gamla".
$uppFil = Join-Path $ROT 'twin\private\uppskalning.txt'  # i repot (gitignorerat): Claude-appens AppData är en egen kopia
$upp = if (Test-Path $uppFil) { (Get-Content $uppFil -Raw).Trim() } else { 'gammal' }  # standard utan fil: gammal (ULTRA klarar inte hela kedjans krav, 0,59 mot 0,55 s)
$ANSIKTE = @{ AF_BLOCK = '5'; AF_VSR = $(if ($upp -eq 'gammal') { '0' } else { 'ULTRA' }) }
if ($env:TWIN_ANSIKTE_GAMMALT -eq '1') { $ANSIKTE = @{ AF_BLOCK = '10'; AF_VSR = '0' } }
# Det skriptet själv satte vid förra starten i samma terminal räknas inte som "redan satt": annars fastnade t.ex.
# AF_VSR=ULTRA i terminalen och ett byte till gammal i uppskalning.txt gav ändå ULTRA (2026-12-11).
foreach ($k in ("$env:TWIN_AF_SATT" -split ',')) { if ($k) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
$afSatt = @()
foreach ($k in $ANSIKTE.Keys) { if (-not [Environment]::GetEnvironmentVariable($k)) { Set-Item "Env:$k" $ANSIKTE[$k]; $afSatt += $k } }
if ($env:AF_VSR -and $env:AF_VSR -ne '0') {  # med ULTRA används varken fotots detaljer eller Real-ESRGAN: ladda dem inte
    foreach ($k in @{ AF_UPPSKALA = '0'; AF_DETALJ = '0'; AF_STORLEK = '1280' }.GetEnumerator()) {
        if (-not [Environment]::GetEnvironmentVariable($k.Key)) { Set-Item "Env:$($k.Key)" $k.Value; $afSatt += $k.Key } }
}
$env:TWIN_AF_SATT = $afSatt -join ','

# Namn och ord som taltolken ska känna igen (privat, gitignorerad)
$tolkOrd = Join-Path $ROT 'brain\data\tolk_ord.txt'
if (-not $env:TWIN_TOLK_ORD -and (Test-Path $tolkOrd)) { $env:TWIN_TOLK_ORD = (Get-Content $tolkOrd -Raw -Encoding UTF8).Trim() }

# namn, port, mapp, python, argument, miljö, matchning för -Stoppa
$TJANSTER = @(
    @{ Namn = 'Reranker (minnet)';      Port = 8799; Mapp = $ROT;                          Py = 'twin\voice\.venv\Scripts\python.exe';
       Arg = @('-u', 'brain\reranker_server.py');  Env = @{ HF_HUB_OFFLINE = '1'; RERANKER_ENHET = $(if ($env:TWIN_RERANKER_ENHET) { $env:TWIN_RERANKER_ENHET } elseif ($Hjarna -ne 'fitqdll') { 'cuda' } else { 'cpu' }) };  Match = 'reranker_server.py' },
    @{ Namn = 'Igenkänning (ansikte/röst)'; Port = 8792; Mapp = "$ROT\twin\voice";        Py = '.venv\Scripts\python.exe';
       Arg = @('-u', 'voice_server.py', '--bara-igenkanning'); Env = @{ HF_HUB_DISABLE_SYMLINKS_WARNING = '1' }; Match = 'voice_server.py' },
    # Röst och ansikte i en och samma process (twin/gpu/tvilling_gpu.py, research/stacken-under-huven-2026-12-06.md):
    # Windows tidsdelar grafikkortet mellan processer, i en process körs de samtidigt. Samma portar som förut (8797, 8794).
    @{ Namn = 'Röst och ansikte (en process)'; Port = 8794; Mapp = "$ROT\twin\gpu";    Py = '.venv\Scripts\python.exe';
       Arg = @('-u', 'tvilling_gpu.py', '--minne', $(if ($env:TWIN_STROM -eq '1') { '16' } else { '12' })) + $(if ($env:TWIN_STROM -eq '1') { @('--taltolk') } else { @() }) + $(if ($Hjarna -eq 'fitqdll') { @('--hjarna-fitq') } else { @() });
       Env = @{ HF_HUB_OFFLINE = '1'; HF_HUB_DISABLE_SYMLINKS_WARNING = '1'; PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True' };
       Match = 'tvilling_gpu.py|voice_server_vox.py|af_server.py' },
    @{ Namn = 'Appen';                  Port = 8790; Mapp = "$ROT\twin\app";               Py = '..\..\brain\.venv\Scripts\python.exe';
       Arg = @('-u', 'server.py');
       Env = @{ TWIN_FACE_URL = 'http://127.0.0.1:8794'; TWIN_TTS_URL = 'http://127.0.0.1:8797'; TWIN_HOST = '0.0.0.0';
              ROBIN_HJARNAN_SER = '1' }; Match = '(?<![\w])server\.py' }
)

. (Join-Path $ROT 'brain\dold_tjanst.ps1')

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
    Start-DoldTjanst $py $t.Arg "$LOGG\$fil.log" "$LOGG\$fil.err.log" $t.Mapp
    foreach ($k in $spara.Keys) { [Environment]::SetEnvironmentVariable($k, $spara[$k]) }
    if (-not (Wait-Port $t.Port 420)) { Write-Host "$($t.Namn) svarar inte efter 7 minuter: se $LOGG\$fil.err.log" -ForegroundColor Red }
}

# Hjärnan på idle först nu, när allt har startat (rösten och ansiktet före hjärnan på grafikkortet), och ett kort
# anrop så att allt den behöver ligger i grafikkortets minne före första frågan
if ($Hjarna -ne 'fitqdll') { & (Join-Path $ROT 'brain\hjarnan.ps1') -GpuKlass $(if ($env:TWIN_HJARNA_KLASS) { $env:TWIN_HJARNA_KLASS } else { 'idle' }) -Motor $Hjarna }
try {
    Invoke-RestMethod -TimeoutSec 60 -Method Post -ContentType 'application/json' http://127.0.0.1:1234/v1/chat/completions `
        -Body '{"model":"robin-hjarna","messages":[{"role":"user","content":"Hej"}],"max_tokens":4}' | Out-Null
} catch { }

Show-Status
Write-Host "Loggar: $LOGG"
Write-Host 'Tvillingen: http://127.0.0.1:8790   Läget: http://127.0.0.1:8790/halsa'
