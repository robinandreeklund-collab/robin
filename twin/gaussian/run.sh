#!/usr/bin/env bash
# Hela kedjan: inspelning -> förbearbetning -> träning -> testvideo.
# Användning: ./run.sh min_inspelning.mp4 [namn]
set -eo pipefail   # inte -u: condas aktiveringsskript använder osatta variabler
ROOT="$(cd "$(dirname "$0")" && pwd)"
TG="$ROOT/TalkingGaussian"
ID="${2:-robin}"
D="$TG/data/$ID"
OUT="$TG/output/$ID"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate twin-gs
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # PyTorch >= 2.6: TalkingGaussians egna checkpoints innehåller numpy-värden


echo "== 1/5 Klipper och skalar videon (512x512, 25 fps)"
python "$ROOT/prepare_video.py" "$1" --task "$ROOT/face_landmarker.task" --out "$D/$ID.mp4"

cd "$TG"
echo "== 2/5 Förbearbetning (ljud, bilder, ansiktsdelning, bakgrund, kropp, landmärken) + huvudspårning med MediaPipe"
for t in 1 3 4 5 6 7; do python data_utils/process.py "$D/$ID.mp4" --task $t; done
python "$ROOT/mp_tracking.py" "$D" --task "$ROOT/face_landmarker.task"   # ersätter BFM-spårningen (task 8-9)

echo "== 3/5 Ljudfeatures (HuBERT – fungerar bättre än DeepSpeech för svenska) + AU/tandmasker"
python data_utils/hubert.py --wav "$D/aud.wav"
python "$ROOT/mp_features.py" "$D" --task "$ROOT/face_landmarker.task"

echo "== 4/5 Träning (mun -> ansikte -> sammanfogning). Räkna med ca 1–2 timmar på ett 5090."
python train_mouth.py -s "$D" -m "$OUT" --audio_extractor hubert
python train_face.py  -s "$D" -m "$OUT" --init_num 2000 --densify_grad_threshold 0.0005 --audio_extractor hubert
python train_fuse.py  -s "$D" -m "$OUT" --opacity_lr 0.001 --audio_extractor hubert

echo "== 5/5 Testvideo på den del av inspelningen som inte användes i träningen"
python synthesize_fuse.py -s "$D" -m "$OUT" --eval --audio_extractor hubert
R="$OUT/test/ours_None/renders/out.mp4"
echo "Klart! Jämför tvillingen med originalet:"
echo "  tvilling: $R"
echo "  original: $OUT/test/ours_None/gt/out.mp4"
echo "Låt den säga något nytt:  ./speak.sh ny_mening.wav $ID"
