"""Väljer bildrutor ur inspelningen (mobilens inspelningsläge) för en 3D-modell av Robins huvud (fotogrammetri i
RealityScan -> Mesh to MetaHuman i Unreal Engine).

Huvudet vrids i gesterna (höger, vänster, upp, ner, luta) medan kameran står still: varje bildruta är en ny vinkel.
Väljer skarpa bilder (Laplace-varians i ansiktet) spridda över vridning/lutning, i full upplösning (samma kamera,
samma inställningar för alla bilder, så att fotogrammetrin kan kalibrera kameran). Sparas privat i
twin/private/metahuman/bilder/.

  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\valj_bilder.py twin\\private\\video\\inspelning_<id>.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")
OUT = HERE.parent / "private" / "metahuman" / "bilder"
STEG = ["lyssna_1", "gest_hoger_1", "gest_vanster_1", "gest_upp_1", "gest_ner_1", "gest_luta_1",
        "gest_hoger_2", "gest_vanster_2", "gest_upp_2", "gest_ner_2"]


def main(video):
    sys.stdout.reconfigure(encoding="utf-8")
    meta = json.loads(Path(video).with_suffix(".json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.jpg"):
        f.unlink()
    w, h = 2160, 3840
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), num_faces=1, output_facial_transformation_matrixes=True,
        output_face_blendshapes=True))
    cands = []
    for sid in STEG:
        s = next(x for x in meta["steg"] if x["id"] == sid)
        t0, dur = s["start"], s["slut"] - s["start"] + (1.0 if sid.startswith("gest") else 0)
        if sid == "lyssna_1":
            dur = 8.0
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}", "-i", video, "-vf", "fps=6",
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        k = 0
        while True:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                break
            fr = np.frombuffer(b, np.uint8).reshape(h, w, 3)
            small = cv2.resize(fr, (w // 4, h // 4))
            r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            if r.face_landmarks:
                pts = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]])
                x0, y0 = pts.min(0).astype(int)
                x1, y1 = pts.max(0).astype(int)
                face = cv2.cvtColor(fr[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
                sharp = cv2.Laplacian(cv2.resize(face, (384, 384)), cv2.CV_64F).var()
                bs = {c.category_name: c.score for c in r.face_blendshapes[0]}
                yaw, pitch, roll = Rotation.from_matrix(np.array(r.facial_transformation_matrixes[0])[:3, :3]).as_euler(
                    "yxz", degrees=True)
                blink = max(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0))
                jaw = bs.get("jawOpen", 0)
                if blink < 0.4 and jaw < 0.15:  # neutralt ansikte: ögon öppna, mun stängd
                    cands.append({"t": t0 + k / 6, "sid": sid, "yaw": float(yaw), "pitch": float(pitch),
                                  "sharp": float(sharp), "fr": fr.copy()})
            k += 1
        p.wait()
        print(f"  {sid}: {sum(c['sid'] == sid for c in cands)} kandidater", flush=True)
    # sprid över vinklar: rutnät 6 x 3 grader, de skarpaste i varje ruta
    picked = []
    for c in sorted(cands, key=lambda c: -c["sharp"]):
        bin_ = (round(c["yaw"] / 6), round(c["pitch"] / 6))
        if sum(1 for p in picked if (round(p["yaw"] / 6), round(p["pitch"] / 6)) == bin_) < 2:
            picked.append(c)
    picked = sorted(picked, key=lambda c: c["t"])[:160]
    for i, c in enumerate(picked):
        cv2.imwrite(str(OUT / f"robin_{i:03d}.jpg"), c["fr"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    yaws = [c["yaw"] for c in picked]
    pitches = [c["pitch"] for c in picked]
    print(f"klart: {len(picked)} bilder, vridning {min(yaws):.0f}..{max(yaws):.0f} grader, "
          f"lutning {min(pitches):.0f}..{max(pitches):.0f} grader -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
