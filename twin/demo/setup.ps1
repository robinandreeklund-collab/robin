# Sätter upp demon på Windows. Känner av grafikkortet:
#   - NVIDIA (RTX 5090, Blackwell/sm_120): PyTorch med CUDA 12.8
#   - annars Z13:an (AMD Ryzen AI Max, Radeon 8060S / gfx1151): PyTorch från AMD:s TheRock-byggen
# Kräver: Python 3.11 eller 3.12 (py-launchern), git, ffmpeg (winget install Gyan.FFmpeg), ca 5 GB disk.
# Kör i twin\demo:  powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = '.venv\Scripts\python.exe'
$nvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)

if (-not (Test-Path $py)) {
  $ver = if ((py -0 2>&1) -match '3\.11') { '3.11' } else { '3.12' }
  py "-$ver" -m venv .venv
}
& $py -m pip install --upgrade pip

if ($nvidia) {
  # cu128-hjulen har kärnor för sm_120 (RTX 50-serien).
  & $py -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio
} else {
  # PyTorch för gfx1151 från AMD:s TheRock-byggen (vanliga ROCm-hjul stöder inte kortet).
  & $py -m pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ torch torchvision torchaudio
}

# MuseTalks beroenden utom mmpose/mmcv/tensorflow (ersatta av MediaPipe i mp_preprocessing.py).
& $py -m pip install "diffusers==0.30.2" "accelerate>=0.28" "transformers==4.39.2" "huggingface_hub==0.30.2" `
  librosa soundfile einops omegaconf opencv-python mediapipe "imageio[ffmpeg]" ffmpeg-python tqdm gdown requests

if (-not (Test-Path MuseTalk)) { git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git }

# Vikterna för inferens (DWPose och SyncNet behövs inte).
Push-Location MuseTalk
& ..\$py -c @"
from huggingface_hub import hf_hub_download as d
M = 'models'
for f in ['musetalkV15/musetalk.json', 'musetalkV15/unet.pth']: d('TMElyralab/MuseTalk', f, local_dir=M)
for f in ['config.json', 'diffusion_pytorch_model.bin']: d('stabilityai/sd-vae-ft-mse', f, local_dir=M + '/sd-vae')
for f in ['config.json', 'pytorch_model.bin', 'preprocessor_config.json']: d('openai/whisper-tiny', f, local_dir=M + '/whisper')
"@
New-Item -ItemType Directory -Force models\face-parse-bisent | Out-Null
if (-not (Test-Path models\face-parse-bisent\79999_iter.pth)) {
  & .\..\.venv\Scripts\gdown.exe 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models\face-parse-bisent\79999_iter.pth
}
if (-not (Test-Path models\face-parse-bisent\resnet18-5c106cde.pth)) {
  curl.exe -sSL https://download.pytorch.org/models/resnet18-5c106cde.pth -o models\face-parse-bisent\resnet18-5c106cde.pth
  # Filen är i PyTorchs gamla tar-format, som torch >= 2.6 vägrar läsa med weights_only. Spara om den en gång.
  & .\..\.venv\Scripts\python.exe -c "import torch; p='models/face-parse-bisent/resnet18-5c106cde.pth'; torch.save(torch.load(p, weights_only=False), p)"
}
Pop-Location

# MediaPipes ansiktsmodell delas med twin\gaussian.
$task = '..\gaussian\face_landmarker.task'
if (-not (Test-Path $task)) {
  curl.exe -sSL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -o $task
}

& $py -c "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', torch.version.cuda or torch.version.hip)"
