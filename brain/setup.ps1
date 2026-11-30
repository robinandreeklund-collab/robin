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

# Modellerna. VRAM-budget på 32 GB: Qwen ~17 GB + kontext, bge-m3 ~1 GB, MuseTalk ~3,5 GB, resten över till STT/TTS.
# Qwen 9B (6 GB) i stället för 27B (17 GB): röst, ansikte och Whisper får plats på samma kort. Svenskan är lite
# sämre; byt tillbaka till 'qwen/qwen3.8-27b' och ROBIN_REASONING=none om kvaliteten är viktigare än farten.
$chat  = 'qwen3.5-9b'
$embed = 'text-embedding-bge-m3'
$have = & $lms ls 2>&1 | Out-String
if ($have -notmatch [regex]::Escape($chat))  { & $lms get 'https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF' --gguf -y }
if ($have -notmatch [regex]::Escape($embed)) { & $lms get 'https://huggingface.co/gpustack/bge-m3-GGUF' --gguf -y }

& $lms server start 2>&1 | Out-Null
$loaded = & $lms ps 2>&1 | Out-String
if ($loaded -notmatch 'robin-hjarna') { & $lms load $chat  --gpu max --context-length 8192 --parallel 1 --identifier robin-hjarna -y }
if ($loaded -notmatch 'robin-minne')  { & $lms load $embed --gpu max --identifier robin-minne -y }
& $lms ps
