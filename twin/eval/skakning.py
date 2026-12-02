"""Skakningar: hur ryckigt huvudet rör sig, bild för bild (inte hur mycket). Mäter ansiktspunkter (näsa, ögon, haka)
med MediaPipe och räknar:
  ryck    medel av andra differensen (acceleration) i % av ansiktsbredden per bild: hög = skakigt
  hf      andel av rörelseenergin över 4 Hz (snabba darrningar; huvudrörelser i tal ligger mest under 3 Hz)
  block   hur mycket större rycket är vid var 10:e bild (motorns blockgränser) än annars: 1 = ingen skillnad

  brain\\.venv\\Scripts\\python.exe twin\\eval\\skakning.py fil1.mp4 fil2.mp4 ...
"""
import sys

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
import mat  # noqa: E402

PUNKTER = [1, 4, 33, 263, 152, 10, 234, 454]


def spar(path):
    lm = mat.landmarker()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    rows, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (512, int(512 * f.shape[0] / f.shape[1])))
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                                int(i * 1000 / fps))
        i += 1
        if not r.face_landmarks:
            rows.append(None)
            continue
        p = np.array([[r.face_landmarks[0][k].x * f.shape[1], r.face_landmarks[0][k].y * f.shape[0]] for k in PUNKTER])
        rows.append(p)
    ok = [x for x in rows if x is not None]
    fw = np.median([np.linalg.norm(x[7] - x[6]) for x in ok])
    P = np.array([x if x is not None else np.full((len(PUNKTER), 2), np.nan) for x in rows])
    return fps, P / fw


def matt(fps, P):
    c = np.nanmean(P, 1)  # ansiktets mitt per bild (x, y)
    acc = np.linalg.norm(np.diff(c, 2, axis=0), axis=1) * 100
    acc = acc[~np.isnan(acc)]
    v = np.diff(c, axis=0)
    v = v[~np.isnan(v).any(1)]
    spec = np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2
    fr = np.fft.rfftfreq(len(v), 1 / fps)
    hf = spec[fr > 4].sum() / spec.sum()
    a2 = np.linalg.norm(np.diff(c, 2, axis=0), axis=1)
    idx = np.arange(len(a2))
    gr = np.nanmean(a2[(idx + 1) % 10 == 0]) / np.nanmean(a2[(idx + 1) % 10 != 0])
    return np.mean(acc), hf, gr


def main():
    print(f"{'fil':40s} {'ryck':>6s} {'hf>4Hz':>7s} {'block':>6s}")
    for f in sys.argv[1:]:
        fps, P = spar(f)
        r, hf, gr = matt(fps, P)
        print(f"{f.split(chr(92))[-1][:40]:40s} {r:6.2f} {hf * 100:6.0f}% {gr:6.2f}")


if __name__ == "__main__":
    main()
