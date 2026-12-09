# Hjärnan i egen llama-server (llama.cpp, MIT) i stället för LM Studio: samma GGUF-fil, samma OpenAI-API och port
# (127.0.0.1:1234, modellnamnet robin-hjarna), men med alla reglage och synlig logg per anrop (promptcachen per plats).
# research/stacken-under-huven-2026-12-06.md steg 4.
#   .\brain\hjarnan.ps1           starta om den inte kör
#   .\brain\hjarnan.ps1 -Stoppa   stoppa (båda motorerna)
#   .\brain\hjarnan.ps1 -Motor fitq   Qwen4-35B-A3B FITQ 3.20 bpw i TensorFold (research/fitq-test-2026-12-08.md)
#                                    i stället för Qwen 3.5 9B i llama.cpp. Standard: $env:TWIN_HJARNA, annars llama.
# Binärerna ligger utanför repot: %LOCALAPPDATA%\Tvillingen\llama.cpp\<bygge> (officiella ggml-org/llama.cpp, CUDA 13.5)
# och %LOCALAPPDATA%\Tvillingen\fitq (TensorFold 1.3.10 + Morrowmakes FITQ-patchar, byggt för Windows).
param([switch]$Stoppa, [string]$Bygge = 'b13032', [string]$GpuKlass = 'idle',
      [ValidateSet('llama', 'fitq')][string]$Motor = $(if ($env:TWIN_HJARNA -in 'llama', 'fitq') { $env:TWIN_HJARNA } else { 'fitq' }))

$ErrorActionPreference = 'Stop'
$LLAMA = Join-Path $env:LOCALAPPDATA "Tvillingen\llama.cpp\$Bygge\llama-server.exe"
$MODELLER = Join-Path $env:USERPROFILE '.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF'
$LOGG = Join-Path $env:LOCALAPPDATA 'Tvillingen\loggar'
New-Item -ItemType Directory -Force $LOGG | Out-Null

function Test-Hjarnan { try { (Invoke-RestMethod -TimeoutSec 2 http://127.0.0.1:1234/health).status -eq 'ok' } catch { $false } }

# Grafikkortets schemaläggningsprioritet (Windows tidsdelar kortet mellan processer, twin/gpu/gpu_prio.py): hjärnan
# skriver långt fortare än talet, så den får vänta när röst och ansikte (realtid) behöver kortet.
function Set-GpuKlass {
    $klass = @{ idle = 0; below = 1; normal = 2; above = 3; high = 4; realtime = 5 }[$GpuKlass]
    if (-not ('GpuPrio' -as [type])) {
        Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class GpuPrio {
    [DllImport("gdi32.dll")] public static extern int D3DKMTSetProcessSchedulingPriorityClass(IntPtr h, int c);
}
'@
    }
    foreach ($p in Get-Process llama-server, tensorfold-native -ErrorAction SilentlyContinue) {
        $s = [GpuPrio]::D3DKMTSetProcessSchedulingPriorityClass($p.Handle, $klass)
        Write-Host "Hjärnans grafikkortsprioritet: $GpuKlass (status $s)"
    }
}

if ($Stoppa) { Get-Process llama-server, tensorfold-native -ErrorAction SilentlyContinue | Stop-Process -Force; return }
if (Test-Hjarnan) {
    $kor = if (Get-Process tensorfold-native -ErrorAction SilentlyContinue) { 'fitq' } else { 'llama' }
    if ($kor -ne $Motor) { Write-Host "OBS: hjärnan kör redan med $kor, inte $Motor (stoppa först med -Stoppa)" -ForegroundColor Yellow }
    else { Write-Host "Hjärnan ($kor): kör redan" }
    Set-GpuKlass; return
}
$FITQ = Join-Path $env:LOCALAPPDATA 'Tvillingen\fitq'
$TF = "$FITQ\inst\native\bin\tensorfold-native.exe"
if ($Motor -eq 'llama' -and -not (Test-Path $LLAMA)) { Write-Host "Hittar inte $LLAMA" -ForegroundColor Yellow; return }
if ($Motor -eq 'fitq' -and -not (Test-Path $TF)) { Write-Host "Hittar inte $TF" -ForegroundColor Yellow; return }

# LM Studio får inte ligga kvar med modellen (dubbelt grafikminne) eller på porten
$lms = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
# (lms skriver t.ex. "No models to unload." på stderr, och med Stop avbröt PowerShell 5 hela skriptet på det)
if (Test-Path $lms) {
    $ErrorActionPreference = 'Continue'
    & $lms unload --all 2>&1 | Out-Null; & $lms server stop 2>&1 | Out-Null
    $ErrorActionPreference = 'Stop'
}

if ($Motor -eq 'fitq') {
    # Inställningarna från svepet 2026-12-08 (hjarnbank, tvillingens promptmönster ca 9 000 token): utan utkastmodell
    # (DFlash2 gissar sällan rätt på fri svenska och sänkte farten till ca 120 tok/s), prefill i steg om 2048 och
    # 2 GiB promptcache i vanligt RAM (8 GiB var bara 0,01 s snabbare och tillsammans med WSL fyllde det RAM:et,
    # då blev hela datorn seg): 0,18 s till första token, 185 tok/s, ca 17 GB grafikminne.
    # --vision: kamerabilder via syntornet (research/fitq-test-2026-12-08.md, Bildstöd); tornet behöver cublasLt på PATH.
    $miljo = @{ TENSORFOLD_MEMORY_RESERVE_GIB = '1'; TF_QWEN4_PREFILL_STEP = '2048'
                CUDA_CACHE_PATH = "$FITQ\cache\nv"; XDG_CACHE_HOME = "$FITQ\cache" }
    foreach ($k in $miljo.Keys) { Set-Item "Env:$k" $miljo[$k] }
    $cudaBin = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64'
    if ((Test-Path $cudaBin) -and ($env:PATH -notlike "*$cudaBin*")) { $env:PATH = "$cudaBin;$env:PATH" }
    $arg = @('serve', "$FITQ\modeller\qwen4", '--name', 'robin-hjarna', '--host', '127.0.0.1', '--port', '1234',
             '--context', '12288', '--parallel', '2', '--max-tokens', '4096', '--kv-cache', 'int8', '--no-thinking',
             '--temperature', '0.7', '--top-p', '0.95', '--top-k', '20', '--prompt-cache-gib', '2', '--no-drafts', '--vision')
    Write-Host 'Startar hjärnan (FITQ, TensorFold) ...'
    Start-Process $TF -ArgumentList $arg -WindowStyle Hidden -RedirectStandardOutput "$LOGG\hjarnan_fitq.log" `
        -RedirectStandardError "$LOGG\hjarnan_fitq.err.log"
    # bara för TensorFold: tjänster som startas senare i samma session får inte ärva cachemapparna (då hittar
    # röstprocessen inte VoxCPM2 i HF-cachen)
    foreach ($k in $miljo.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    $slut = (Get-Date).AddSeconds(600)
    while ((Get-Date) -lt $slut -and -not (Test-Hjarnan)) { Start-Sleep -Milliseconds 700 }
    if (Test-Hjarnan) { Write-Host 'Hjärnan (FITQ) redo på http://127.0.0.1:1234 (robin-hjarna)'; Set-GpuKlass }
    else { Write-Host "Hjärnan svarar inte: se $LOGG\hjarnan_fitq.err.log" -ForegroundColor Red }
    return
}

# -c 24576 -np 2: två platser om 12288 (samtalet och bakgrund/spekulativ start), som i LM Studio.
# --cache-reuse 256: återanvänd cachen även när en bit mitt i prompten ändrats (KV-förskjutning).
$arg = @('-m', "$MODELLER\Qwen3.5-9B-Q8_0.gguf", '--mmproj', "$MODELLER\mmproj-Qwen3.5-9B-BF16.gguf",
         '--alias', 'robin-hjarna', '--host', '127.0.0.1', '--port', '1234', '-ngl', '999', '-fa', 'on',
         '-c', '24576', '-np', '2', '--cache-reuse', '256', '--jinja')
Write-Host 'Startar hjärnan (llama-server) ...'
Start-Process $LLAMA -ArgumentList $arg -WindowStyle Hidden -RedirectStandardOutput "$LOGG\hjarnan_llama.log" `
    -RedirectStandardError "$LOGG\hjarnan_llama.err.log"
$slut = (Get-Date).AddSeconds(120)
while ((Get-Date) -lt $slut -and -not (Test-Hjarnan)) { Start-Sleep -Milliseconds 700 }
if (Test-Hjarnan) {
    Write-Host 'Hjärnan redo på http://127.0.0.1:1234 (robin-hjarna)'
    Set-GpuKlass
} else { Write-Host "Hjärnan svarar inte: se $LOGG\hjarnan_llama.err.log" -ForegroundColor Red }
