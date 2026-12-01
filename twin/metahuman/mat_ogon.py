"""Mäter pupillavståndet i det ortografiska porträttet (forbered_huvud.py steg1) med MediaPipe, för skalan.

  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\mat_ogon.py
"""
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
D = HERE.parent / "private" / "metahuman"
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")


def main():
    img = cv2.imread(str(D / "ortho_fram.png"))
    h, w = img.shape[:2]
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), num_faces=1))
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        raise SystemExit("inget ansikte i ortho_fram.png")
    p = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]])
    a, b = p[468], p[473]  # pupillernas mitt (irislandmärken)
    meta = json.load(open(D / "ortho_fram.json"))
    out = {**meta, "ipd_px": float(np.linalg.norm(a - b)), "mitt_px": ((a + b) / 2).tolist()}
    json.dump(out, open(D / "ortho_matt.json", "w"))
    print(out)


if __name__ == "__main__":
    main()
