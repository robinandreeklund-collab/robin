# Hjärnan i egen llama-server (llama.cpp, MIT) i stället för LM Studio: samma GGUF-fil, samma OpenAI-API och port
# (127.0.0.1:1234, modellnamnet robin-hjarna), men med alla reglage och synlig logg per anrop (promptcachen per plats).
# research/stacken-under-huven-2026-12-06.md steg 4.
#   .\brain\hjarnan.ps1           starta om den inte kör
#   .\brain\hjarnan.ps1 -Stoppa   stoppa (båda motorerna)
#   .\brain\hjarnan.ps1 -Motor fitq   Qwen 3.5 9B FITQ 5.0 bpw i TensorFold (egen konvertering 2026-12-09, 6,95 GB,
#                                    KL 0,0035 mot bf16) i stället för samma modell i Q8_0 i llama.cpp.
#                                    Standard: $env:TWIN_HJARNA, annars fitq (Robins val 2026-12-09).
# Binärerna ligger utanför repot: %LOCALAPPDATA%\Tvillingen\llama.cpp\<bygge> (officiella ggml-org/llama.cpp, CUDA 13.5)
# och %LOCALAPPDATA%\Tvillingen\fitq (TensorFold 1.4.2 + brain/tensorfold/tvillingen.patch, byggt för
# Windows, i mappen inst-1.4.2). $env:TWIN_FITQ_INST = 'inst' ger den förra motorn (1.3.10).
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
$INST = if ($env:TWIN_FITQ_INST) { $env:TWIN_FITQ_INST } else { 'inst-1.4.2' }
$TF = "$FITQ\$INST\native\bin\tensorfold-native.exe"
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
    # FITQ-9B (Qwen 3.5 9B, 5.0 bpw): ca 220-240 tok/s med MTP (Q8 i llama.cpp 156), snabbare prefill (0,29 s mot
    # 0,44 s för 4 800 token) och ca 3 GB mindre grafikminne. Bildtornet läses i bf16 ur modeller\qwen3_5_9b\vision,
    # kamerans JPEG avkodas med libjpeg-turbo. Qwen 3.5-familjen har bf16/fp8-cache, inte int8 (--kv-cache int8 vägras).
    # TF_QWEN_REQUEST_STARTS: promptcachen sparar vid varje meddelandes början, så hela systemprompten (ca 6 800 token)
    # återanvänds; utan den bara vid passgränsen 4 096. 6 GiB promptcache: med 2 GiB kastades lägen från fjärde frågan,
    # och varje utkastning kostade ca 50 ms före första token (hjarnbank: 0,30 -> 0,22 s, Q8 0,26 s).
    # TF_CUT_REPLY/TF_CUT_MIN (vår ändring i TensorFold): inget läge sparas i slutet av frågan (<bakgrund> byts varje gång, så
    # det återanvändes aldrig men kostade 330 MB kopiering före första token) och korta repliker får inget eget promptpass.
    # Verktygsrundor räknar i gengäld om frågan (hjarnbank med MTP: 0,26 -> 0,18 s till första token).
    # --drafter: modellens eget MTP-lager gissar ett token i förväg och huvudmodellen kontrollerar det (samma svar, ca 20 %
    # snabbare); djup 1 är bäst på svenska (drygt hälften av gissningarna håller, djup 2-3 kostar mer än de ger).
    # --spill-gib 0: inga promptlägen på disk. Utan den sparade TensorFold upp till 32 GB (delar av samtal) i
    # %USERPROFILE%\.cache\tensorfold\spilled, utan att svaren blev snabbare.
    # --embedding-residency host: ordtabellen (2,0 GB, uppackad till bf16) ligger i vanligt RAM: 11,2 -> 9,3 GiB på kortet,
    # samma svar och samma ordtakt.
    $miljo = @{ TENSORFOLD_MEMORY_RESERVE_GIB = '1'; CUDA_CACHE_PATH = "$FITQ\cache\nv"; XDG_CACHE_HOME = "$FITQ\cache"
                TF_QWEN_REQUEST_STARTS = '1'; TF_CUT_REPLY = '0'; TF_CUT_MIN = '256'; TF_MTP_DRAFTS = '1'
                TENSORFOLD_LIBTURBOJPEG = (Join-Path $env:LOCALAPPDATA 'Tvillingen\libjpeg-turbo\bin\turbojpeg.dll') }
    # Förinläsningen (brain/robin_brain/forlas.py): motorn kan fortsätta från ett läge före varje </bakgrund.
    # Prompten läses i korta steg, så att ett svar som kastas (TWIN_FORE) släpper kortet mitt i läsningen.
    if ($env:TWIN_FORLAS -eq '1') {
        $miljo.TF_CUT_TEXT = '</bakgrund'
        $miljo.TENSORFOLD_PREFILL_POLICY = 'fcfs'; $miljo.TENSORFOLD_PREFILL_TOKENS = '256'
    }
    foreach ($k in $miljo.Keys) { Set-Item "Env:$k" $miljo[$k] }
    $cudaBin = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64'
    if ((Test-Path $cudaBin) -and ($env:PATH -notlike "*$cudaBin*")) { $env:PATH = "$cudaBin;$env:PATH" }
    $arg = @('serve', "$FITQ\modeller\qwen3_5_9b", '--name', 'robin-hjarna', '--host', '127.0.0.1', '--port', '1234',
             '--context', '12288', '--parallel', '2', '--max-tokens', '4096', '--no-thinking',
             '--temperature', '0.7', '--top-p', '0.95', '--top-k', '20', '--prompt-cache-gib', '6', '--spill-gib', '0', '--vision',
             '--drafter', "$FITQ\modeller\qwen3_5_9b\mtp", '--embedding-residency', 'host')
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
