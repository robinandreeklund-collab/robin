#!/usr/bin/env bash
# Installerar TalkingGaussian för RTX 5090 (Blackwell, sm_120) på Linux eller WSL2 (Ubuntu 22.04/24.04).
# Kräver: NVIDIA-drivrutin >= 570, conda (Miniconda/Miniforge), git, ffmpeg, ca 30 GB disk.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
TG="$ROOT/TalkingGaussian"
COMMIT=9bd34f732e30cd94c0a9a087a125d2dda228e258   # testad version av TalkingGaussian
ENV=twin-gs

echo "== 1/6 Hämtar TalkingGaussian"
if [ ! -d "$TG" ]; then git clone https://github.com/Fictionarry/TalkingGaussian "$TG"; fi
git -C "$TG" checkout -q "$COMMIT"
git -C "$TG" submodule update --init --recursive

echo "== 2/6 Skapar conda-miljön $ENV (Python 3.10)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.10
conda activate "$ENV"
# CUDA 12.8-kompilator (behövs för att bygga rasteriseraren för sm_120)
if ! command -v nvcc >/dev/null || ! nvcc --version | grep -Eq "release 12\.(8|9)|release 13"; then
  conda install -y -c "nvidia/label/cuda-12.8.1" cuda-toolkit
fi
export CUDA_HOME="${CONDA_PREFIX}"
export TORCH_CUDA_ARCH_LIST="12.0"

echo "== 3/6 PyTorch med CUDA 12.8"
pip install --upgrade pip wheel setuptools ninja
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "== 4/6 Python-paket"
pip install "numpy<2" plyfile tqdm scipy pillow opencv-python pandas matplotlib rich packaging \
  scikit-learn tensorboard tensorboardX face_alignment python_speech_features numba resampy \
  soundfile librosa configargparse lpips imageio-ffmpeg "transformers<5" mediapipe

echo "== 5/6 Bygger CUDA-tillägg för RTX 5090"
# Små fixar för nyare CUDA/PyTorch: FLT_MAX-include och C++17.
grep -q "<float.h>" "$TG/submodules/simple-knn/simple_knn.cu" || sed -i '1i #include <float.h>' "$TG/submodules/simple-knn/simple_knn.cu"
sed -i 's/-std=c++14/-std=c++17/g' "$TG/gridencoder/setup.py"
pip install --no-build-isolation "$TG/submodules/diff-gaussian-rasterization" "$TG/submodules/simple-knn" "$TG/gridencoder"
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"

echo "== 6/6 Hämtar förtränade hjälpmodeller"
(cd "$TG" && bash scripts/prepare.sh)
curl -sSL -o "$ROOT/face_landmarker.task" \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

python -c "import torch; print('GPU:', torch.cuda.get_device_name(0), '| arch', torch.cuda.get_device_capability(0))"
cat <<MSG

Klart! Ett manuellt steg återstår (licens kräver registrering):
  1. Registrera dig och ladda ner Basel Face Model 2009: https://faces.dmi.unibas.ch/bfm/main.php?nav=1-1-0&id=details
  2. Lägg 01_MorphableModel.mat i: $TG/data_utils/face_tracking/3DMM/
  3. Kör:  conda activate $ENV && (cd $TG/data_utils/face_tracking && python convert_BFM.py)
MSG
