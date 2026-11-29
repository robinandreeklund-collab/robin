"""Ersätter två svårinstallerade steg i TalkingGaussian med MediaPipe:

1. au.csv – Action Units (blink, ögonbryn, kinder, mun) i OpenFace-format.
   TalkingGaussian läser AU01, AU04, AU05, AU06, AU07, AU25 och AU45.
   Värdena räknas om från MediaPipes 52 "blendshapes" (ARKit-stil) till OpenFace-skalan 0–5.
2. teeth_mask/<n>.npy – var tänderna syns i varje bild (ersätter EasyPortrait/mmcv).
   Tänder = ljusa, färgsvaga pixlar innanför den inre läppkonturen.

Användning (efter `process.py`, som skapar data/<id>/ori_imgs/):
  python mp_features.py data/robin --task face_landmarker.task
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

INNER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

# OpenFace-AU <- MediaPipe/ARKit-blendshapes (medelvärde vänster/höger)
AU_MAP = {
    "AU01": ["browInnerUp"],
    "AU02": ["browOuterUpLeft", "browOuterUpRight"],
    "AU04": ["browDownLeft", "browDownRight"],
    "AU05": ["eyeWideLeft", "eyeWideRight"],
    "AU06": ["cheekSquintLeft", "cheekSquintRight"],
    "AU07": ["eyeSquintLeft", "eyeSquintRight"],
    "AU09": ["noseSneerLeft", "noseSneerRight"],
    "AU10": ["mouthUpperUpLeft", "mouthUpperUpRight"],
    "AU12": ["mouthSmileLeft", "mouthSmileRight"],
    "AU14": ["mouthDimpleLeft", "mouthDimpleRight"],
    "AU15": ["mouthFrownLeft", "mouthFrownRight"],
    "AU17": ["mouthShrugLower"],
    "AU20": ["mouthStretchLeft", "mouthStretchRight"],
    "AU23": ["mouthPressLeft", "mouthPressRight"],
    "AU25": ["jawOpen", "mouthClose"],  # specialfall nedan: läppar isär
    "AU26": ["jawOpen"],
    "AU45": ["eyeBlinkLeft", "eyeBlinkRight"],
}
SCALE = 3.0  # blendshape 0–1 -> ungefär OpenFace-intensitet (blink hamnar ~0–2 som TalkingGaussian förväntar)


def frames(ori_dir):
    files = sorted(Path(ori_dir).glob("*.jpg"), key=lambda p: int(p.stem))
    if not files:
        raise SystemExit(f"Inga bilder i {ori_dir}. Kör process.py först.")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--task", required=True)
    args = ap.parse_args()
    d = Path(args.data_dir)
    files = frames(d / "ori_imgs")
    (d / "teeth_mask").mkdir(exist_ok=True)

    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=args.task),
        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True))

    rows, last = [], None
    for k, f in enumerate(files):
        bgr = cv2.imread(str(f))
        h, w = bgr.shape[:2]
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), k * 40)
        ok = bool(res.face_landmarks)
        if ok:
            bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
            pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])
            last = (bs, pts)
        elif last is not None:
            bs, pts = last  # håll kvar föregående bild om detektionen missar
        else:
            bs, pts = {}, None

        au = {}
        for name, keys in AU_MAP.items():
            au[name] = float(np.mean([bs.get(x, 0.0) for x in keys])) * SCALE
        au["AU25"] = float(np.clip(bs.get("jawOpen", 0) * 1.5 - bs.get("mouthClose", 0), 0, 1)) * SCALE
        rows.append((int(f.stem), k * 0.04, 0.98 if ok else 0.0, 1 if ok else 0, au))

        # tandmask
        mask = np.zeros((h, w), bool)
        if pts is not None:
            poly = np.zeros((h, w), np.uint8)
            cv2.fillPoly(poly, [pts[INNER_LIP].astype(np.int32)], 1)
            if poly.any():
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                v, s = hsv[..., 2].astype(float), hsv[..., 1].astype(float)
                inside = poly.astype(bool)
                vthr = max(70.0, 0.55 * np.percentile(v[inside], 97))
                cand = inside & (v >= vthr) & (s <= 120)
                cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
                mask = cand
        np.save(d / "teeth_mask" / f"{f.stem}.npy", mask)
        if k % 500 == 0:
            print(f"  {k}/{len(files)}")

    names = list(AU_MAP)
    with open(d / "au.csv", "w") as fh:
        fh.write("frame, timestamp, confidence, success, " + ", ".join(f"{n}_r" for n in names) + "\n")
        for frame, ts, conf, succ, au in rows:
            fh.write(f"{frame + 1}, {ts:.3f}, {conf:.2f}, {succ}, " + ", ".join(f"{au[n]:.2f}" for n in names) + "\n")
    blink = np.array([r[4]["AU45"] for r in rows])
    print(f"Klart: {len(rows)} bilder. au.csv + teeth_mask/. Blink (AU45) max {blink.max():.2f}, "
          f"andel bilder med blink {np.mean(blink > 1.0):.1%}.")


if __name__ == "__main__":
    main()
