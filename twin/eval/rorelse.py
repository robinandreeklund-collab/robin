"""Munrörelse och huvudrörelse per modell, jämfört med Robins riktiga video (twin/private/eval/original.mp4).

  mun p95    munöppningen (inre läppar / ansiktshöjd), 95:e percentilen under tal; i % av originalets
  mun median medianen när ljudet är starkt (talande bildrutor), i % av originalets
  sida/höjd  ansiktsmittens rörelse i % av ansiktsbredden: spann (hur långt) och fart (medel per sekund)
  vrid       huvudets vridning åt sidan (yaw), spann i grader (grovt, ur näsa mot kinder)

  brain\\.venv\\Scripts\\python.exe twin\\eval\\rorelse.py avatarforcing af_strom ditto musetalk_v4
"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mat  # noqa: E402

EVAL = mat.EVAL


def mat_video(path):
    lm = mat.landmarker()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    rows, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)),
                                int(i * 1000 / fps))
        i += 1
        if not r.face_landmarks:
            rows.append([np.nan] * 5)
            continue
        p = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]])
        fh = np.linalg.norm(p[152] - p[10])
        fw = np.linalg.norm(p[454] - p[234])
        c = (p[234] + p[454]) / 2
        yaw = np.degrees(np.arcsin(np.clip(2 * (p[4, 0] - c[0]) / fw, -1, 1)))
        rows.append([np.linalg.norm(p[13] - p[14]) / fh, c[0], c[1], fw, yaw])
    return fps, np.array(rows)


def sammanfatta(fps, a, wav=None):
    ok = ~np.isnan(a).any(1)
    a = a[ok]
    op = a[:, 0]
    fw = np.median(a[:, 3])
    tal = np.ones(len(op), bool)
    if wav is not None and wav.exists():
        env = mat.envelope(wav, fps, int(ok.sum()))
        tal = env > np.percentile(env, 50)
    v = np.abs(np.diff(a[:, 1:3], axis=0)).sum(1) / fw * fps
    return {"mun_p95": np.percentile(op[tal], 95), "mun_med": np.median(op[tal]),
            "sida": np.ptp(a[:, 1]) / fw * 100, "hojd": np.ptp(a[:, 2]) / fw * 100, "fart": v.mean() * 100,
            "vrid": np.ptp(a[:, 4]), "bredd": np.ptp(a[:, 3]) / fw * 100}


def main():
    modeller = sys.argv[1:] or ["avatarforcing", "af_strom", "ditto", "musetalk_v4"]
    fps, a = mat_video(EVAL / "original.mp4")
    org = sammanfatta(fps, a)
    print(f"{'modell':14s} {'mun p95':>8s} {'mun med':>8s} {'sida%':>6s} {'höjd%':>6s} {'fart%/s':>8s} {'vrid°':>6s} {'zoom%':>6s}")
    print(f"{'original':14s} {'100%':>8s} {'100%':>8s} {org['sida']:6.1f} {org['hojd']:6.1f} {org['fart']:8.1f} "
          f"{org['vrid']:6.1f} {org['bredd']:6.1f}")
    for m in modeller:
        rs = []
        for v in sorted((EVAL / m).glob("*.mp4")):
            fps, a = mat_video(v)
            rs.append(sammanfatta(fps, a, EVAL / "ljud" / f"{v.stem}.wav"))
        med = {k: float(np.median([r[k] for r in rs])) for k in rs[0]}
        print(f"{m:14s} {med['mun_p95'] / org['mun_p95'] * 100:7.0f}% {med['mun_med'] / org['mun_med'] * 100:7.0f}% "
              f"{med['sida']:6.1f} {med['hojd']:6.1f} {med['fart']:8.1f} {med['vrid']:6.1f} {med['bredd']:6.1f}")


if __name__ == "__main__":
    main()
