"""Avatarprovets mätning: samma siffror för varje modell, jämfört med Robins riktiga video.

Per klipp (MediaPipe FaceLandmarker på varje bildruta):
  synk      korrelation mellan munöppning och ljudets styrka (bästa fördröjning inom ±200 ms), högre = bättre.
  fördröjn. vid bästa korrelationen, i ms (positiv = munnen kommer efter ljudet).
  identitet SFace-likhet (cosinus) mot bilder ur originalvideon; >0,6 brukar räknas som samma person.
  skärpa    Laplace-varians i munnen (normaliserad storlek), i procent av originalets.
  tänder    ljus och detalj i öppen mun (95:e percentilen av ljusstyrkan innanför läpparna) delat med kindernas
            ljusstyrka i samma bild, i procent av originalets. Utan kinderna mätte det mest belysningen: ansiktet ur
            källfotot är ~24 % ljusare än originalvideon (2026-12-06).
  darr      hur mycket stabila ansiktspunkter skakar mellan bildrutor (andra differensen), i procent av originalets;
            lägre = lugnare.

  brain\\.venv\\Scripts\\python.exe twin\\eval\\mat.py            -> tabell + twin/private/eval/resultat.json
"""
import json
import sys
import wave
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "private" / "eval"
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")
SFACE = str(HERE / "modeller" / "sface.onnx")
MODELLER = sys.argv[1:] or ["musetalk", "avtr1"]   # mappnamn i twin/private/eval/

INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
STABLE = [33, 133, 362, 263, 1, 4, 168, 6, 197, 195, 5, 234, 454, 10, 152]
FIVE = [(33, 133), (362, 263), (4,), (61,), (291,)]  # högra ögat, vänstra ögat, nästipp, mungiporna (bildens vänster först)


def landmarker():
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), running_mode=vision.RunningMode.VIDEO, num_faces=1))


def analyse(video: str, sface, refs=None, max_frames=None):
    lm = landmarker()
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    opening, stable, sharp, teeth, ids, i = [], [], [], [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        h, w = fr.shape[:2]
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)),
                                  int(i * 1000 / fps))
        if not res.face_landmarks:
            opening.append(np.nan); stable.append(None); i += 1
            continue
        p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]])
        face = np.linalg.norm(p[152] - p[10])
        opening.append(np.linalg.norm(p[13] - p[14]) / face)
        stable.append(p[STABLE] / face)
        # munnen i fast storlek
        mx0, my0 = p[[61, 291, 0, 17]].min(0); mx1, my1 = p[[61, 291, 0, 17]].max(0)
        pad = 0.25 * (mx1 - mx0)
        x0, y0, x1, y1 = int(max(0, mx0 - pad)), int(max(0, my0 - pad)), int(min(w, mx1 + pad)), int(min(h, my1 + pad))
        if x1 - x0 > 8 and y1 - y0 > 8:
            m = cv2.resize(cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA)
            sharp.append(cv2.Laplacian(m, cv2.CV_64F).var())
        if opening[-1] > 0.04:
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [p[INNER].astype(np.int32)], 255)
            lum = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[mask > 0]
            if lum.size > 30:
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                kind = np.concatenate([g[max(0, int(y) - 6):int(y) + 6, max(0, int(x) - 6):int(x) + 6].ravel()
                                       for x, y in p[[50, 280, 101, 330]]])
                teeth.append(np.percentile(lum, 95) / max(1.0, float(np.median(kind))))
        if i % 10 == 0:
            five = np.array([p[list(ix)].mean(0) for ix in FIVE], np.float32)
            face_box = np.array([*p.min(0), *(p.max(0) - p.min(0)), *five.ravel(), 1.0], np.float32)
            crop = sface.alignCrop(fr, face_box)
            ids.append(sface.feature(crop).ravel())
        i += 1
    return dict(fps=fps, opening=np.array(opening, float), stable=stable, sharp=np.array(sharp), teeth=np.array(teeth),
                ids=np.array(ids))


def envelope(wav: Path, fps: float, n: int):
    with wave.open(str(wav)) as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
    hop = sr / fps
    seg = [x[int(k * hop):int((k + 1) * hop)] for k in range(n)]  # bildrutor efter ljudets slut = tystnad
    return np.array([np.sqrt(np.mean(s ** 2) + 1e-9) if s.size else 1e-4 for s in seg])


def sync(opening, env, fps):
    o = np.nan_to_num(opening - np.nanmean(opening))
    e = np.log(env); e = e - e.mean()
    best = (-1, 0)
    for lag in range(-int(0.2 * fps), int(0.2 * fps) + 1):
        a, b = (o[lag:], e[:len(e) - lag]) if lag >= 0 else (o[:lag], e[-lag:])
        n = min(len(a), len(b))
        if n > 10:
            c = np.corrcoef(a[:n], b[:n])[0, 1]
            if c > best[0]:
                best = (c, lag)
    return best[0], best[1] * 1000 / fps


def jitter(stable):
    s = [x for x in stable if x is not None]
    if len(s) < 3:
        return np.nan
    s = np.array(s)
    return float(np.mean(np.linalg.norm(s[2:] - 2 * s[1:-1] + s[:-2], axis=-1)))


def cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float((a @ b.T).mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sface = cv2.FaceRecognizerSF.create(SFACE, "")
    print("originalet ...", flush=True)
    org = analyse(str(EVAL / "original.mp4"), sface)
    base = dict(skarpa=float(np.median(org["sharp"])), tander=float(np.median(org["teeth"])), darr=jitter(org["stable"]))
    ut = {"original": base, "modeller": {}}
    for mod in MODELLER:
        d = EVAL / mod
        if not d.exists():
            continue
        rows = {}
        for v in sorted(d.glob("*.mp4")):
            wav = EVAL / "ljud" / f"{v.stem}.wav"
            a = analyse(str(v), sface)
            r = dict(identitet=cos(a["ids"], org["ids"]) if len(a["ids"]) else None,
                     skarpa=100 * float(np.median(a["sharp"])) / base["skarpa"] if len(a["sharp"]) else None,
                     tander=100 * float(np.median(a["teeth"])) / base["tander"] if len(a["teeth"]) else None,
                     darr=100 * jitter(a["stable"]) / base["darr"])
            if wav.exists():
                r["synk"], r["fordrojning_ms"] = sync(a["opening"], envelope(wav, a["fps"], len(a["opening"])), a["fps"])
            rows[v.stem] = r
            print(mod, v.stem, {k: round(x, 3) if isinstance(x, float) else x for k, x in r.items()}, flush=True)
        keys = ["synk", "fordrojning_ms", "identitet", "skarpa", "tander", "darr"]
        ut["modeller"][mod] = {"klipp": rows, "median": {k: float(np.nanmedian([r[k] for r in rows.values() if r.get(k) is not None]))
                                                        for k in keys if any(r.get(k) is not None for r in rows.values())}}
    (EVAL / "resultat.json").write_text(json.dumps(ut, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nMEDIAN (originalet = 100 % för skärpa, tänder, darr)")
    print(f"{'modell':10} {'synk':>6} {'ms':>6} {'ident.':>7} {'skärpa':>7} {'tänder':>7} {'darr':>6}")
    for mod, x in ut["modeller"].items():
        m = x["median"]
        print(f"{mod:10} {m.get('synk', 0):6.2f} {m.get('fordrojning_ms', 0):6.0f} {m.get('identitet', 0):7.2f} "
              f"{m.get('skarpa', 0):6.0f}% {m.get('tander', 0):6.0f}% {m.get('darr', 0):5.0f}%")


if __name__ == "__main__":
    main()
