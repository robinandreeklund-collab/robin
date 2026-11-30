"""Väljer det bästa porträttet ur Robins video för en porträttbaserad avatar (AVTR-1 m.fl.).

Kriterier per bildruta (MediaPipe FaceLandmarker): huvudet rakt mot kameran (liten vridning), ögonen öppna, munnen
stängd eller nästan, ansiktet skarpt (Laplace-varians), och ansiktet stort nog. Den bästa beskärs till ett kvadratiskt
porträtt (huvud + axlar) i hög upplösning.

  brain\\.venv\\Scripts\\python.exe twin\\eval\\valj_portratt.py <video> <ut.png>
"""
import math
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation

TASK = __file__.replace("eval\\valj_portratt.py", "gaussian\\face_landmarker.task").replace("eval/valj_portratt.py", "gaussian/face_landmarker.task")


def main(video, out, step=5):
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_facial_transformation_matrixes=True, output_face_blendshapes=True))
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    best, i = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (w // 3, h // 3))
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)),
                                      int(i * 1000 / fps))
            if res.face_landmarks:
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
                yaw, pitch, roll = Rotation.from_matrix(np.array(res.facial_transformation_matrixes[0])[:3, :3]).as_euler("yxz", degrees=True)
                p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]])
                x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
                face = cv2.cvtColor(frame[int(y0):int(y1), int(x0):int(x1)], cv2.COLOR_BGR2GRAY)
                sharp = cv2.Laplacian(face, cv2.CV_64F).var() if face.size else 0
                blink = max(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0))
                jaw = bs.get("jawOpen", 0)
                # lägre är bättre: vridning, blink, öppen mun; skärpan drar ner
                score = abs(yaw) + abs(pitch) + 0.5 * abs(roll) + 40 * blink + 60 * max(0, jaw - 0.05) - 0.02 * sharp
                if best is None or score < best[0]:
                    best = (score, i, frame.copy(), (x0, y0, x1, y1), (yaw, pitch, roll, blink, jaw, sharp))
        i += 1
    score, idx, frame, (x0, y0, x1, y1), (yaw, pitch, roll, blink, jaw, sharp) = best
    cx, cy, fh = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0)
    side = int(min(frame.shape[1], fh * 2.4))
    sx = int(min(max(0, cx - side / 2), frame.shape[1] - side))
    sy = int(min(max(0, cy - side * 0.45), frame.shape[0] - side))
    crop = frame[sy:sy + side, sx:sx + side]
    cv2.imwrite(out, cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_AREA))
    print(f"bästa bildruta {idx} ({idx / fps:.1f} s): vridning {yaw:.1f}/{pitch:.1f}/{roll:.1f} grader, blink {blink:.2f}, "
          f"mun {jaw:.2f}, skärpa {sharp:.0f} -> {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
