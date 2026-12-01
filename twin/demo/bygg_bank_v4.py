"""Bygger rörelsebank v4 (studiostil) av det genererade uttrycksmaterialet i twin/private/video/nytt_material/.

27 av klippen börjar i exakt samma bildruta (genererade från samma stillbild), så allt kan sättas ihop sömlöst:
  tomgång   JHtk9 + dYdtX + dJBrD efter varandra (lugna, stängd mun, blinkningar), mjuka övergångar inbakade,
            loopar sömlöst.
  gester    reaktioner och huvudrörelser (namn som hjärnans verktyg "rorelse"); klipp som inte slutar i
            startposen får en inbakad återgång, handklippen (annan startbild) passas in mot ansiktet.
  bounds    tomgångsbilder som ligger närmast startbilden (där en gest kan börja utan synligt hopp).
Format 3:4, 768x1024, 25 bilder/s (24 -> 25 genom 4 % snabbare uppspelning).

  brain\\.venv\\Scripts\\python.exe twin\\demo\\bygg_bank_v4.py   -> twin/demo/private/robin_v4.mp4 + .json
"""
import json
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "private" / "video" / "nytt_material"
OUT = HERE / "private" / "robin_v4.mp4"
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")
OW, OH = 768, 1024
FPS = 25
IDLE = ["B6gZd", "kwlyg", "JHtk9"]  # ca 40 s lugnt lyssnande, blinkningar
# namn -> (klipp, läge). läge: "vanlig", "inpassad" (annan startbild), ("del", a, b) bildrutor a..b
GESTER = {
    "titta_hoger": ("asOHt", ("del", 0, 92)),  # Robins höger = bildens vänster (kontrollerat i bilderna)
    "titta_vanster": ("asOHt", ("del", 92, None)),
    "titta_upp": ("5ehU8", "vanlig"),
    "nicka": ("7cXis", "vanlig"),
    "skaka_huvudet": ("Tz9ne", "vanlig"),
    "prata_1": ("cHQ3V", "vanlig"),  # pratar lugnt: huvudrörelser att lägga under talet (munnen ersätts av MuseTalk)
    "prata_2": ("ufQQI", "vanlig"),
    "luta_huvudet": ("0GWDw", "vanlig"),
    "le": ("ZTuEs", "vanlig"),
    "skratta": ("t9iq7", "vanlig"),
    "fundera": ("gzttA", "vanlig"),
    "forvanad": ("whxq5", "vanlig"),
    "chockad": ("8f17B", "vanlig"),
    "ledsen": ("oFq2A", "vanlig"),
    "skeptisk": ("5KVBU", "vanlig"),
    "hoja_ogonbrynen": ("FKfIn", "vanlig"),
    "blinka": ("VVXdc", "vanlig"),
    "sucka": ("7RQKa", "vanlig"),
    "missnojd": ("VfAWt", "vanlig"),
    "pase": ("4Idjd", "inpassad"),
    "stopp": ("1WeCM", "inpassad"),
    "sten": ("9aiRk", "inpassad"),
}
STABIL = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1]  # ögonvrår och näsryggen: följer huvudet, inte minen

_det = None


def punkter(f):
    global _det
    if _det is None:
        _det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=TASK), num_faces=1))
    r = _det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    h, w = f.shape[:2]
    return np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float32)


def las(n):
    cap = cv2.VideoCapture(str(SRC / f"{n}.mp4"))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr


def diff(a, b):
    return float(np.abs(cv2.resize(a, (96, 128)).astype(np.float32) - cv2.resize(b, (96, 128)).astype(np.float32)).mean())


def tona(a, b, k):
    """k bildrutor som tonar från a till b (utan a och b själva), smoothstep."""
    out = []
    for i in range(1, k + 1):
        t = i / (k + 1)
        t = t * t * (3 - 2 * t)
        out.append(cv2.addWeighted(a, 1 - t, b, t, 0))
    return out


def main():
    S0 = las(IDLE[0])[0]
    sh, sw = S0.shape[:2]
    pS = punkter(S0)
    cx = float(pS[STABIL][:, 0].mean())
    cw = int(round(sh * 3 / 4))
    x0 = int(np.clip(cx - cw / 2, 0, sw - cw))

    def ram(f):
        return cv2.resize(f[:, x0:x0 + cw], (OW, OH), interpolation=cv2.INTER_LANCZOS4)

    S = ram(S0)

    def ut(fr):
        return [ram(f) for f in fr]

    # ---- tomgång ----
    idle = []
    for n in IDLE:
        fr = ut(las(n))
        if idle:
            idle += tona(idle[-1], fr[0], 6)
        idle += fr
    k = max(6, min(14, int(diff(idle[-1], S) * 2)))
    idle += tona(idle[-1], S, k)  # loopen sluter sig mot startbilden
    n_idle = len(idle)
    d = np.array([diff(f, S) for f in idle])
    bounds = [0]
    for s in range(12, n_idle - 6, 25):  # en startpunkt per sekund: den bild i fönstret som ligger närmast startbilden
        w = d[s:s + 25]
        if len(w):
            bounds.append(int(s + np.argmin(w)))
    print(f"tomgång {n_idle} bilder ({n_idle / FPS:.1f} s), {len(bounds)} startpunkter, avvikelse vid start "
          f"{np.mean(d[bounds]):.1f} (medel i tomgången {d.mean():.1f})")

    alla = list(idle)
    gester = {}
    for namn, (klipp, lage) in GESTER.items():
        src = las(klipp)
        if lage == "inpassad":
            p0 = punkter(src[0])
            M, _ = cv2.estimateAffinePartial2D(p0[STABIL], pS[STABIL], method=cv2.LMEDS)
            src = [cv2.warpAffine(f, M, (sw, sh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
                   for f in src]
        if isinstance(lage, tuple):
            _, a, b = lage
            src = src[a:b]
        fr = ut(src)
        seq = []
        if diff(fr[0], S) > 3:
            seq += tona(S, fr[0], 8)
        seq += fr
        de = diff(fr[-1], S)
        if de > 3:
            seq += tona(fr[-1], S, max(8, min(16, int(de * 1.5))))
        gester[namn] = [len(alla), len(seq)]
        alla += seq
        print(f"  {namn:16s} {klipp}: {len(seq)} bilder, slut-avvikelse {de:.1f}", flush=True)

    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}",
                          "-r", str(FPS), "-i", "pipe:0", "-c:v", "libx264", "-crf", "12", "-preset", "slow",
                          "-pix_fmt", "yuv420p", str(OUT)], stdin=subprocess.PIPE)
    for f in alla:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    manifest = {"fps": FPS, "idle": [0, n_idle], "bounds": bounds, "gestures": gester,
                "kalla": {"mapp": "nytt_material", "tomgang": IDLE, "gester": {k: v[0] for k, v in GESTER.items()}}}
    OUT.with_suffix(".json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    cv2.imwrite(str(HERE / "private" / "robin_v4_start.jpg"), S)
    print(f"klart: {len(alla)} bilder ({len(alla) / FPS:.0f} s) -> {OUT}")


if __name__ == "__main__":
    main()
