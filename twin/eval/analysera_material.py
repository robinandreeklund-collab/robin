"""Analyserar nytt videomaterial (twin/private/video/nytt_material/): per klipp ljudnivå, identitet mot Robins
riktiga video (SFace, samma som avatarprovet), huvudrörelse, munöppning och om klippet börjar och slutar i samma
neutrala pose (för rörelsebanken). Resultat: tabell + twin/private/video/nytt_material_analys/analys.json.

  brain\\.venv\\Scripts\\python.exe twin\\eval\\analysera_material.py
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

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "private" / "video" / "nytt_material"
OUT = HERE.parent / "private" / "video" / "nytt_material_analys"
ORIG = HERE.parent / "private" / "eval" / "original.mp4"
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")
SFACE = str(HERE / "modeller" / "sface.onnx")
FIVE = [(33, 133), (362, 263), (4,), (61,), (291,)]


def frames(path, size=None):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def lm():
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), num_faces=1, output_facial_transformation_matrixes=True))


def punkter(det, f):
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None, None
    h, w = f.shape[:2]
    p = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float32)
    return p, np.array(r.facial_transformation_matrixes[0])


def ident(sface, f, p):
    five = np.array([p[list(ix)].mean(0) for ix in FIVE], np.float32)
    box = np.array([*p.min(0), *(p.max(0) - p.min(0)), *five.ravel(), 1.0], np.float32)
    return sface.feature(sface.alignCrop(f, box)).ravel()


def ljud(path):
    r = subprocess.run(["ffmpeg", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True)
    mean = [l for l in r.stderr.splitlines() if "mean_volume" in l]
    mx = [l for l in r.stderr.splitlines() if "max_volume" in l]
    return float(mean[0].split()[-2]) if mean else None, float(mx[0].split()[-2]) if mx else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    det = lm()
    sface = cv2.FaceRecognizerSF.create(SFACE, "")
    refs = []
    for i, f in enumerate(frames(ORIG)):
        if i % 15 == 0:
            p, _ = punkter(det, f)
            if p is not None:
                refs.append(ident(sface, f, p))
    refs = np.array(refs)
    refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    print(f"{len(refs)} referensbilder ur originalet")
    ut = {}
    for v in sorted(DIR.glob("*.mp4")):
        ids, yaw, pitch, mun, first, last, fsz = [], [], [], [], None, None, []
        fl = list(frames(v))
        for i, f in enumerate(fl):
            p, M = punkter(det, f)
            if p is None:
                continue
            if i % 3 == 0:
                e = ident(sface, f, p)
                ids.append(e / np.linalg.norm(e))
            R = M[:3, :3]
            yaw.append(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
            pitch.append(np.degrees(np.arcsin(-R[1, 2])))
            mun.append(np.linalg.norm(p[13] - p[14]) / np.linalg.norm(p[33] - p[263]))
            fsz.append(np.linalg.norm(p[33] - p[263]) / f.shape[1])
        a = cv2.resize(fl[0], (128, 128)).astype(float)
        b = cv2.resize(fl[-1], (128, 128)).astype(float)
        sim = np.array(ids) @ refs.T
        mv, mx = ljud(v)
        ut[v.stem] = {
            "sek": len(fl) / 24, "identitet": float(np.median(sim.max(1))) if len(sim) else None,
            "identitet_min": float(sim.max(1).min()) if len(sim) else None,
            "vridning": [float(np.min(yaw)), float(np.max(yaw))], "lutning": [float(np.min(pitch)), float(np.max(pitch))],
            "mun_max": float(np.max(mun)), "zoom": float(np.max(fsz) / fsz[0]) if fsz else None,
            "start_slut_diff": float(np.abs(a - b).mean()), "ljud_medel_db": mv, "ljud_max_db": mx,
        }
        r = ut[v.stem]
        print(f"{v.stem}: id {r['identitet']:.2f} (min {r['identitet_min']:.2f}), vrid {r['vridning'][0]:.0f}..{r['vridning'][1]:.0f}, "
              f"mun {r['mun_max']:.2f}, zoom {r['zoom']:.2f}, start/slut {r['start_slut_diff']:.1f}, ljud {mv} dB (max {mx})", flush=True)
    # samma startbild i alla klipp?
    starts = {v.stem: cv2.resize(next(frames(v)), (128, 128)).astype(float) for v in sorted(DIR.glob("*.mp4"))}
    ks = list(starts)
    d = [np.abs(starts[ks[0]] - starts[k]).mean() for k in ks]
    print("startbild jämfört med första klippet:", ", ".join(f"{k} {x:.1f}" for k, x in zip(ks, d)))
    (OUT / "analys.json").write_text(json.dumps(ut, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
