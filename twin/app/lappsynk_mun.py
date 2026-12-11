"""Munöppningen bild för bild (face_alignment, 68 punkter, i Avatar Forcings venv där vikterna redan finns):
inre läpparnas avstånd (punkt 62-66) genom ansiktshöjden (näsryggen 27 till hakan 8). Skriver en .npy.
  twin\\avatarforcing\\.venv\\Scripts\\python.exe twin\\app\\lappsynk_mun.py <cfr.mp4> <ut.npy>"""
import sys

import cv2
import face_alignment
import numpy as np
import torch

mp4, ut = sys.argv[1], sys.argv[2]
if torch.cuda.is_available():  # tak på 3 GB: utan det växte ansiktsletaren till 16 GB och trängde undan tvillingen (2026-12-11)
    torch.cuda.set_per_process_memory_fraction(3 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False  # face_alignment slår på det, och då provar cuDNN stora arbetsminnen för varje ny bildstorlek
cap = cv2.VideoCapture(mp4)
vals, box, i = [], None, 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    if box is None or i % 50 == 0:  # ansiktet letas upp ibland, annars samma ruta (snabbare)
        lm = fa.get_landmarks(rgb)
        if lm:
            p = lm[0]
            x0, y0 = p.min(0) - 40
            x1, y1 = p.max(0) + 40
            box = [x0, y0, x1, y1]
    else:
        lm = fa.get_landmarks(rgb, detected_faces=[box])
    if lm:
        p = lm[0]
        vals.append(float(np.linalg.norm(p[62] - p[66]) / max(1e-6, np.linalg.norm(p[27] - p[8]))))
    else:
        vals.append(np.nan)
    i += 1
np.save(ut, np.array(vals, dtype=np.float32))
print(f"{len(vals)} bilder, ansikte i {np.mean(~np.isnan(vals)):.3f}")
