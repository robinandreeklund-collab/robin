# Hjärnan i egen llama-server (llama.cpp, MIT) i stället för LM Studio: samma GGUF-fil, samma OpenAI-API och port
# (127.0.0.1:1234, modellnamnet robin-hjarna), men med alla reglage och synlig logg per anrop (promptcachen per plats).
# research/stacken-under-huven-2026-12-06.md steg 4.
#   .\brain\hjarnan.ps1           starta om den inte kör
#   .\brain\hjarnan.ps1 -Stoppa   stoppa
# Binärerna ligger utanför repot: %LOCALAPPDATA%\Tvillingen\llama.cpp\<bygge> (officiella ggml-org/llama.cpp, CUDA 13.5).
param([switch]$Stoppa, [string]$Bygge = 'b13032')

$ErrorActionPreference = 'Stop'
$LLAMA = Join-Path $env:LOCALAPPDATA "Tvillingen\llama.cpp\$Bygge\llama-server.exe"
$MODELLER = Join-Path $env:USERPROFILE '.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF'
$LOGG = Join-Path $env:LOCALAPPDATA 'Tvillingen\loggar'
New-Item -ItemType Directory -Force $LOGG | Out-Null

function Test-Hjarnan { try { (Invoke-RestMethod -TimeoutSec 2 http://127.0.0.1:1234/health).status -eq 'ok' } catch { $false } }

if ($Stoppa) { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force; return }
if (Test-Hjarnan) { Write-Host 'Hjärnan (llama-server): kör redan'; return }
if (-not (Test-Path $LLAMA)) { Write-Host "Hittar inte $LLAMA" -ForegroundColor Yellow; return }

# LM Studio får inte ligga kvar med modellen (dubbelt grafikminne) eller på porten
$lms = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
# (lms skriver t.ex. "No models to unload." på stderr, och med Stop avbröt PowerShell 5 hela skriptet på det)
if (Test-Path $lms) {
    $ErrorActionPreference = 'Continue'
    & $lms unload --all 2>&1 | Out-Null; & $lms server stop 2>&1 | Out-Null
    $ErrorActionPreference = 'Stop'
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
if (Test-Hjarnan) { Write-Host 'Hjärnan redo på http://127.0.0.1:1234 (robin-hjarna)' } else { Write-Host "Hjärnan svarar inte: se $LOGG\hjarnan_llama.err.log" -ForegroundColor Red }
