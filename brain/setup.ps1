# Ordnar hjärnan på RTX 5090-datorn: Python-miljö + modellerna i LM Studio med fasta namn.
# Kör i brain\:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Kan köras om när som helst (t.ex. efter omstart), det som redan finns hoppas över.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = '.venv\Scripts\python.exe'
$lms = "$env:USERPROFILE\.lmstudio\bin\lms.exe"

if (-not (Test-Path $py)) { py -3.12 -m venv .venv }
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet "openai>=1.60" numpy wordfreq  # wordfreq: ordboken (svenska ordfrekvenser)
# För webbappen (twin/app): tal till text, röst, och att bygga ansiktet från ett foto.
& $py -m pip install --quiet faster-whisper nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" piper-tts mediapipe scipy pillow

# lms skriver vanliga meddelanden på stderr, som Windows PowerShell annars ser som fel.
$ErrorActionPreference = 'Continue'

# Modellerna. VRAM-budget på 32 GB (uppmätt 2026-12-02 med allt igång samtidigt: hjärna, röst, Avatar Forcing och
# Whisper): topp 26,0 GB, inget spill till delat minne. Qwen 27B i IQ4_XS (unsloth, 14,2 GB) ryms; Q4_K_M (17 GB)
# gjorde det inte (spill, 9 s till första svaret). Hjärnan är sedan 2026-12 9B (27B är borttagen från datorn), sedan
# 2026-12-06 i Q8_0 (10,5 GB): renare svenska än Q4_K_M, samma tid till första ord (research/promptstorlek-och-fart).
$chat  = 'qwen3.5-9b@q8_0'
$chatUrl = 'https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-Q8_0.gguf'
$embed = 'text-embedding-bge-m3'
$have = & $lms ls 2>&1 | Out-String
$nycklar = (& $lms ls --json 2>$null | ConvertFrom-Json).modelKey  # varianterna (@q8_0) syns bara här
if ($nycklar -notcontains $chat)  { & $lms get $chatUrl --gguf -y }  # bildförståelsen: mmproj-Qwen3.5-9B-BF16.gguf i samma mapp
if ($have -notmatch [regex]::Escape($embed)) { & $lms get 'https://huggingface.co/gpustack/bge-m3-GGUF' --gguf -y }

& $lms server start 2>&1 | Out-Null
$loaded = & $lms ps 2>&1 | Out-String
# MTP: 27B-filen gav 206 tecken/s mot 280 utan. 9B-filen (lmstudio-community) har inget MTP-huvud (mat_fart.py).
if ($loaded -notmatch 'robin-hjarna') { & $lms load $chat  --gpu max --context-length 12288 --parallel 2 --no-speculative-draft-mtp --identifier robin-hjarna -y }
if ($loaded -notmatch 'robin-minne')  { & $lms load $embed --gpu off --identifier robin-minne -y }  # på processorn: 12 ms per mening, sparar grafikminne
& $lms ps
