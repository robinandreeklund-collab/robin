"""Vilka av rörelsens 20 riktningar styr huvud, leende, ögonbryn och ögon? Mäter det (MediaPipe: huvudets vinklar och
ansiktets blendshapes) på tomgång och tal, och anpassar ett linjärt samband alfa -> mått. af_motor använder det för
gester (en nick = en kurva i "pitch" som räknas om till riktningarna, utan klippbyten) och för blinkspärren (ögonen får
blinka men inte vara slutna i flera sekunder). Skriver private/riktningar_<bild>.npz.

  .venv\\Scripts\\python.exe riktningar.py
"""
import hashlib
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import soundfile as sf
import torch
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.signal import resample_poly

import af_motor as am

HERE = Path(__file__).resolve().parent
MATT = ["pitch", "yaw", "roll", "blink_v", "blink_h", "le", "rynka", "bryn_upp", "bryn_inre", "bryn_ner", "titta_upp",
        "kak", "pussmun", "lapp", "blick_h", "blick_v"]
BS = {"blink_v": ["eyeBlinkLeft"], "blink_h": ["eyeBlinkRight"], "le": ["mouthSmileLeft", "mouthSmileRight"],
      "rynka": ["mouthFrownLeft", "mouthFrownRight"], "bryn_upp": ["browOuterUpLeft", "browOuterUpRight"],
      "bryn_inre": ["browInnerUp"], "bryn_ner": ["browDownLeft", "browDownRight"],
      "titta_upp": ["eyeLookUpLeft", "eyeLookUpRight"], "kak": ["jawOpen"], "pussmun": ["mouthPucker"]}


def matare():
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(HERE.parent / "gaussian" / "face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True))


def mat(lm, frames):
    rows, keep = [], []
    for i, f in enumerate(frames):
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), i * 40)
        if not r.face_landmarks:
            continue
        R = np.array(r.facial_transformation_matrixes[0])[:3, :3]
        pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        yaw = np.degrees(np.arcsin(-np.clip(R[2, 0], -1, 1)))
        roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        b = {c.category_name: c.score for c in r.face_blendshapes[0]}
        p = r.face_landmarks[0]
        lapp = abs(p[14].y - p[13].y) / abs(p[152].y - p[10].y)  # läppöppningen (inre läppar / ansiktshöjd)
        # blicken i förhållande till huvudet: + = Robins vänster / uppåt
        bh = (b["eyeLookOutLeft"] + b["eyeLookInRight"] - b["eyeLookInLeft"] - b["eyeLookOutRight"]) / 2
        bv = (b["eyeLookUpLeft"] + b["eyeLookUpRight"] - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2
        rows.append([pitch, yaw, roll] + [np.mean([b[k] for k in BS[m]]) for m in MATT[3:-3]] + [lapp, bh, bv])
        keep.append(i)
    return np.array(rows), keep


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    bild = Path(sys.argv[1]) if sys.argv[1:] else HERE / "private" / "robin_v4.jpg"
    m = am.Motor(str(bild))
    m.stabil = None
    m.gest_av = True  # rå rörelse: ingen blinkspärr eller gest när den mäts
    lats, frames = [m.idle_lat / am.TOMGANG_DAMP], []
    with torch.no_grad(), m._ac():
        L = lats[0]
        for i in range(0, am.TOMGANG, am.BLOCK):
            frames += m.decode(L[:, i:i + am.BLOCK])
        for namn in ["01_halsning", "03_glad", "05_fraga", "06_lang", "08_skratt", "10_jobb"]:
            f = HERE.parent / "private" / "eval" / "ljud" / f"{namn}.wav"
            if not f.exists():
                continue
            x, sr = sf.read(str(f), dtype="float32")
            x16 = resample_poly(x if x.ndim == 1 else x.mean(1), 24000, sr)
            pcm = (x16 * 32767).clip(-32768, 32767).astype("<i2").tobytes()
            s = am.Session(m, 0)
            got, lat = [], []
            orig = m.decode

            def spara(l, *args, o=orig):
                lat.append(l.detach().clone())
                return o(l, *args)
            m.decode = spara
            for i in range(0, len(pcm), 9600):
                s.lagg_ljud(pcm[i:i + 9600])
                got += s.step(False)
            got += s.step(True)
            m.decode = orig
            lats.append(torch.cat(lat, 1)[:, :len(got)])
            frames += got
    allt = torch.cat(lats, 1)
    Y, keep = mat(matare(), frames)
    with torch.autocast("cuda", enabled=False):
        a = (allt[0, keep].float() @ m._Q()).cpu().numpy()
    X = np.c_[a, np.ones(len(a))]
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X @ B
    r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    for k, n in enumerate(MATT):
        print(f"{n:10s} R² {r2[k]:.2f}  medel {Y[:, k].mean():7.3f}  spridning {Y[:, k].std():6.3f}  "
              f"p5 {np.percentile(Y[:, k], 5):7.3f}  p95 {np.percentile(Y[:, k], 95):7.3f}", flush=True)
    fil = HERE / "private" / f"riktningar_{hashlib.md5(open(bild, 'rb').read()).hexdigest()[:10]}.npz"
    np.savez(fil, B=B, namn=np.array(MATT), r2=r2, medel=Y.mean(0), std=Y.std(0),
             p5=np.percentile(Y, 5, 0), p50=np.percentile(Y, 50, 0), p95=np.percentile(Y, 95, 0),
             alfa_std=a.std(0))
    print("sparat", fil.name, len(Y), "bilder")


if __name__ == "__main__":
    main()
