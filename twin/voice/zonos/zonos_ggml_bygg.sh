#!/bin/bash
# Bygger zonos3.cpp (ggml, CUDA för RTX 5090 = sm_120) i WSL och hämtar GGUF-filerna (backbone-ptq, ljudkodare,
# talarkodare). Rust behövs för textnormaliseringen.
set -e
export PATH="/root/.cargo/bin:/usr/local/cuda-12.8/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export CUDA_HOME=/usr/local/cuda-12.8
DEBIAN_FRONTEND=noninteractive apt-get install -y -q cmake build-essential pkg-config libssl-dev ffmpeg >/dev/null
command -v cargo >/dev/null || (curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null)
cd /opt/ZONOS3
git -c http.version=HTTP/1.1 submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm 2>&1 | tail -2
cd servers/ggml
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-cuda -j 16 2>&1 | tail -3
ls build-cuda | grep -i zonos
uv run --no-project --with huggingface_hub python -c "
from huggingface_hub import hf_hub_download
for f in ['gguf/backbone-ptq.gguf','gguf/zac-keep2.gguf','gguf/spk-encoder.gguf']:
    print(hf_hub_download('Zyphra/ZONOS3-Mini', f, local_dir='.'))"
echo GGML KLAR
