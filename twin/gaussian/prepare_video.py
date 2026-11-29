"""Gör en inspelning redo för TalkingGaussian.

- Hittar ansiktet i hela videon och väljer ett fast, kvadratiskt utsnitt (huvud + hals/axlar).
- Skalar till 512x512 och 25 bilder/s (krav från TalkingGaussian).
- Kontrollerar att ansiktet syns i alla bilder och att huvudet inte rör sig för mycket.

Användning:
  python prepare_video.py inspelning.mp4 --task face_landmarker.task --out data/robin/robin.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision


def face_boxes(video, task, step):
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=task),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    boxes, missing, i = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if res.face_landmarks:
                p = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]])
                boxes.append([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
            else:
                missing += 1
        i += 1
    cap.release()
    return np.array(boxes), missing, i, fps, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--scale", type=float, default=2.2, help="utsnittets sida i förhållande till ansiktets höjd")
    args = ap.parse_args()

    boxes, missing, n, fps, W, H = face_boxes(args.video, args.task, step=5)
    if len(boxes) == 0:
        raise SystemExit("Hittade inget ansikte i videon.")
    dur = n / fps
    print(f"Video: {W}x{H}, {fps:.1f} fps, {dur:.0f} s. Ansikte saknas i {missing} av {missing + len(boxes)} kontrollerade bilder.")
    if missing > 0:
        print("VARNING: TalkingGaussian kräver att ansiktet syns i ALLA bilder. Klipp bort delar där du är utanför bild.")
    if dur < 60:
        print("VARNING: under 1 minut. 3–5 minuter ger mycket bättre resultat.")

    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    fh = np.median(boxes[:, 3] - boxes[:, 1])
    move = max(np.ptp(cx), np.ptp(cy)) / fh
    if move > 0.35:
        print(f"VARNING: huvudet flyttar sig mycket ({move:.2f} × ansiktshöjd). Sitt stilla, telefonen på stativ.")

    side = int(min(fh * args.scale, W, H))
    x0 = int(np.clip(np.median(cx) - side / 2, 0, W - side))
    y0 = int(np.clip(np.median(cy) - side * 0.42, 0, H - side))  # lite mer plats under hakan
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f"crop={side}:{side}:{x0}:{y0},scale={args.size}:{args.size}:flags=lanczos,fps=25"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.video), "-vf", vf,
           "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(out)]
    subprocess.run(cmd, check=True)
    (out.parent / "crop.json").write_text(json.dumps({"x": x0, "y": y0, "side": side, "src": str(args.video)}))
    print(f"Klart: {out} (utsnitt {side}px från x={x0}, y={y0})")


if __name__ == "__main__":
    main()
