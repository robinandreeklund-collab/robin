#!/usr/bin/env bash
# Renderar avatarprovets tio meningar med AVTR-1 (i WSL, /root/tvilling/avtr-1).
# Porträttet (twin/private/eval/portratt.png) registreras som avataren "robin" och som bakgrunden "robin_rum",
# så att Robins eget rum syns bakom honom. Allt stannar lokalt: ut till twin/private/eval/avtr1/.
#
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/Users/robin/Documents/robin/twin/eval/avtr1_rendera.sh
set -eo pipefail
export PATH=/root/.pixi/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
REPO=/mnt/c/Users/robin/Documents/robin
EVAL=$REPO/twin/private/eval
OUT=$EVAL/avtr1
S=$(ls -d /root/.cache/huggingface/hub/models--avaturn-live--avtr-1/snapshots/*/avatars_artifacts | head -1)
mkdir -p "$OUT"
# AVTR-1 vill ha liggande 1920x1080 (twin/eval/avtr1_portratt.py gör dem av porträttet)
for d in "$S" /root/tvilling/avtr-1/artifacts/main/avatars_artifacts; do
  cp -f "$EVAL/robin_169.png" "$d/reference_frames/robin.png"
  cp -f "$EVAL/rum_169.png" "$d/backgrounds/robin_rum.png"
done
# avataren cachas: rensa ev. gammal förberedelse av "robin"
find /root/tvilling/avtr-1/artifacts -iname '*robin*' -not -name 'robin.png' -not -name 'robin_rum.png' -exec rm -rf {} + 2>/dev/null || true
cd /root/tvilling/avtr-1
for wav in "$EVAL"/ljud/*.wav; do
  id=$(basename "$wav" .wav)
  [ -s "$OUT/$id.mp4" ] && continue
  t0=$(date +%s.%N)
  pixi run generate_offline --speech "$wav" --avatar robin --bg robin_rum --out "/tmp/$id.mp4"
  cp -f "/tmp/$id.mp4" "$OUT/$id.mp4"
  echo "klar: $id ($(echo "$(date +%s.%N) - $t0" | bc) s)"
done
# tomgång / lyssnar-läge, 10 s
[ -s "$OUT/tomgang.mp4" ] || { pixi run generate_offline --duration 10 --avatar robin --bg robin_rum --out /tmp/tomgang.mp4 && cp -f /tmp/tomgang.mp4 "$OUT/tomgang.mp4"; }
echo "== ALLA KLARA"
