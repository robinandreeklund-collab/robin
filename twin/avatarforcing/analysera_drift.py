"""Vilka av Avatar Forcings 20 rörelseriktningar flyttar och zoomar huvudet (drift i rutan)?

Rörelsen per bild är r_d = Q @ alfa, där Q (512x20) är de ortonormerade riktningarna (LIA). Vi räknar alfa för
tomgången och ett talklipp, mäter näsans läge, ansiktets bredd och munöppningen i de avkodade bilderna (MediaPipe),
och visar hur mycket varje riktning hänger ihop med dem. -> private/drift.json
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

import af_motor as am

HERE = Path(__file__).resolve().parent
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")


def matt(frames):
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), running_mode=vision.RunningMode.VIDEO, num_faces=1))
    out = []
    for i, im in enumerate(frames):
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)),
                                i * 40)
        if not r.face_landmarks:
            out.append([np.nan] * 5)
            continue
        p = r.face_landmarks[0]
        h, w = im.shape[:2]
        yaw = (p[4].x - (p[234].x + p[454].x) / 2) / max(1e-6, p[454].x - p[234].x)  # näsan relativt kinderna
        out.append([p[4].x * w, p[4].y * h, (p[454].x - p[234].x) * w, (p[14].y - p[13].y) * h, yaw])
    return np.array(out)


def main():
    m = am.Motor(str(HERE / "private" / "robin_v4.jpg"))
    W = m.G.motion_autoencoder.dec.direction.weight.float()
    Q, _ = torch.linalg.qr(W + 1e-8)  # samma som LIA:s Direction
    lat = m.idle_lat[0].float()
    alfa = (lat @ Q).cpu().numpy()  # (600, 20)
    rest = (lat - (lat @ Q) @ Q.T).norm(dim=1).mean().item()
    print(f"rest utanför riktningarna: {rest:.3f} (latentnorm {lat.norm(dim=1).mean().item():.3f})")
    f = matt(m.idle_frames)
    ok = ~np.isnan(f).any(1)
    namn = ["näsa_x", "näsa_y", "bredd", "mun", "yaw"]
    res = {}
    for j in range(alfa.shape[1]):
        a = alfa[ok, j]
        res[j] = {"std": float(a.std()), **{n: float(np.corrcoef(a, f[ok, k])[0, 1]) for k, n in enumerate(namn)}}
        print(f"riktning {j:2d}: std {a.std():.3f}  " + "  ".join(f"{n} {res[j][n]:+.2f}" for n in namn))
    # linjär modell: hur mycket av näsans x/y och bredden förklaras av alfa (R²)
    X = np.c_[alfa[ok], np.ones(ok.sum())]
    for k, n in enumerate(namn):
        b, *_ = np.linalg.lstsq(X, f[ok, k], rcond=None)
        pred = X @ b
        r2 = 1 - ((f[ok, k] - pred) ** 2).sum() / ((f[ok, k] - f[ok, k].mean()) ** 2).sum()
        res[f"r2_{n}"] = float(r2)
        res[f"koef_{n}"] = b[:-1].tolist()
        print(f"{n}: R² {r2:.2f}, spann {np.ptp(f[ok, k]):.1f}")
    (HERE / "private" / "drift.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
