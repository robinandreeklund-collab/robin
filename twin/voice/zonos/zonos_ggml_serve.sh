#!/bin/bash
export PATH="/usr/local/cuda-12.8/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
cd /opt/ZONOS3/servers/ggml
exec ./build-cuda/zonos3-server gguf/backbone-ptq.gguf --gpu --spk-encoder gguf/spk-encoder.gguf --host 127.0.0.1 --port 1919
