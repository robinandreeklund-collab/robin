#!/usr/bin/env bash
# Låter tvillingen säga valfritt ljud (t.ex. din klonade röst från ElevenLabs eller ett röstmemo).
# Användning: ./speak.sh ljud.wav [namn]   ->  output/<namn>/speak_<ljud>.mp4
set -eo pipefail   # inte -u: condas aktiveringsskript använder osatta variabler
ROOT="$(cd "$(dirname "$0")" && pwd)"
TG="$ROOT/TalkingGaussian"
ID="${2:-robin}"
D="$TG/data/$ID"; OUT="$TG/output/$ID"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate twin-gs
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # PyTorch >= 2.6: TalkingGaussians egna checkpoints innehåller numpy-värden
NAME="$(basename "${1%.*}")"
TMP="$OUT/speak/$NAME.wav"
mkdir -p "$OUT/speak"
ffmpeg -y -loglevel error -i "$1" -ac 1 -ar 16000 "$TMP"
cd "$TG"
python data_utils/hubert.py --wav "$TMP"
python synthesize_fuse.py -s "$D" -m "$OUT" --use_train --audio "${TMP%.wav}_hu.npy" --audio_extractor hubert
ffmpeg -y -loglevel error -i "$OUT/train/ours_None/renders/out.mp4" -i "$1" -c:v copy -c:a aac -shortest "$OUT/speak_$NAME.mp4"
echo "Klart: $OUT/speak_$NAME.mp4"
