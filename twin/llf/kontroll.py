"""Kvalitetskontroll av inspelningsstationens tagningar innan de används för träning. Allt körs lokalt.

  twin\\avatarforcing\\.venv\\Scripts\\python.exe twin/llf/kontroll.py <dagsmapp, t.ex. twin/private/livelinkface/2026-12-07>

Per tagning (telefonens .mov, annars datorns video.mp4):
  - ansiktet: syns det i varje bild (10 bilder/s), storlek, läge, hur mycket det flyttar sig
  - utsnittet: ryms träningens fasta utsnitt (samma beräkning som avatarforcing/trana_data.py) i bilden
  - skärpa (Laplace-varians i ansiktet), ljus (ansiktets medelljus), rörelse i bakgrunden (t.ex. tv)
  - ljud: topp, klippning, brusgolv, talnivå
  - synk: munnens öppning (JawOpen ur LLF:s CSV) mot ljudets styrka, bästa förskjutning i ms
  - bildrutor: tappade rutor (luckor i tidsstämplarna), CSV-rader mot bildrutor, rader utan ansiktsdata
Skriver kontroll.json och kontroll_ark.jpg (en bild per tagning) i dagsmappen (gitignorerad).
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

TWIN = Path(__file__).resolve().parent.parent
MODELL = Path(r"C:\Users\robin\Documents\robin\twin\gaussian\face_landmarker.task")
if not MODELL.exists():
    MODELL = TWIN / "gaussian" / "face_landmarker.task"
REF = Path(r"C:\Users\robin\Documents\robin\twin\avatarforcing\private\robin_v5.jpg")
REF_BOX, REF_PAD = (57, 131, 1885, 1959), 256  # ur af_server.log: "ansiktsruta (...) (med 256 px kant)"
FPS = 10
BREDD = 540


def ffprobe(f, *args):
    return subprocess.run(["ffprobe", "-v", "error", *args, str(f)], capture_output=True, text=True).stdout


def bilder(f):
    info = json.loads(ffprobe(f, "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json"))
    w, h = info["streams"][0]["width"], info["streams"][0]["height"]
    H = int(round(h * BREDD / w / 2) * 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf", f"fps={FPS},scale={BREDD}:{H}", "-f", "rawvideo",
                        "-pix_fmt", "bgr24", "pipe:1"], capture_output=True, check=True).stdout
    n = len(r) // (BREDD * H * 3)
    return np.frombuffer(r, np.uint8)[:n * BREDD * H * 3].reshape(n, H, BREDD, 3)


def ljud(f, sr=16000):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
                       capture_output=True).stdout
    return np.frombuffer(r, np.float32)


def geo(lm, f):
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    p, h, w = r.face_landmarks[0], f.shape[0], f.shape[1]
    xs = np.array([q.x for q in p]) * w
    ys = np.array([q.y for q in p]) * h
    return {"cx": (p[234].x + p[454].x) / 2 * w, "cy": (p[33].y + p[263].y + p[152].y) / 3 * h,
            "w": (p[454].x - p[234].x) * w, "box": (xs.min(), ys.min(), xs.max(), ys.max())}


def referens(lm):
    """Ansiktets bredd och läge i referensrutan (som trana_data.py: fw, fx, fy)."""
    full = cv2.imread(str(REF))
    g = geo(lm, full)
    side = REF_BOX[2] - REF_BOX[0]
    return g["w"] / side, (g["cx"] + REF_PAD - REF_BOX[0]) / side, (g["cy"] + REF_PAD - REF_BOX[1]) / side


def sync(csvfil, a, sr=16000):
    """Bästa förskjutning mellan munnens öppning och ljudets styrka. Positivt = ljudet kommer efter munnen."""
    rader = list(csv.DictReader(open(csvfil, encoding="utf-8")))
    if len(rader) < 120 or "JawOpen" not in rader[0]:
        return None
    jaw = np.array([float(r["JawOpen"]) for r in rader])
    tom = float(np.mean([all(float(r[k]) == 0 for k in ("JawOpen", "EyeBlinkLeft", "MouthClose")) for r in rader]))
    fps = len(rader) / (len(a) / sr)
    hop = sr / fps
    env = np.array([np.sqrt(np.mean(a[int(i * hop):int((i + 1) * hop)] ** 2) + 1e-12) for i in range(len(jaw))])
    env = 20 * np.log10(env)
    j = (jaw - jaw.mean()) / (jaw.std() + 1e-9)
    e = (env - env.mean()) / (env.std() + 1e-9)
    best = (-2.0, 0)
    for lag in range(-int(0.5 * fps), int(0.5 * fps) + 1):
        if lag >= 0:
            c = np.mean(j[:len(j) - lag] * e[lag:]) if lag < len(j) else -1
        else:
            c = np.mean(j[-lag:] * e[:len(e) + lag])
        if c > best[0]:
            best = (float(c), lag)
    return {"lag_ms": round(best[1] / fps * 1000), "korr": round(best[0], 2), "csv_rader": len(rader),
            "csv_tomma_andel": round(tom, 3), "csv_fps": round(fps, 1)}


def ljudmatt(a, sr=16000):
    if len(a) == 0:
        return None
    rms = np.array([np.sqrt(np.mean(a[i:i + sr // 20] ** 2) + 1e-12) for i in range(0, len(a) - sr // 20, sr // 20)])
    db = 20 * np.log10(rms)
    return {"topp_dbfs": round(float(20 * np.log10(np.abs(a).max() + 1e-12)), 1),
            "klippt_andel": round(float(np.mean(np.abs(a) > 0.99)), 5),
            "brusgolv_db": round(float(np.percentile(db, 10)), 1), "talniva_db": round(float(np.percentile(db, 90)), 1)}


def tappade(f):
    rader = ffprobe(f, "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0").split()
    t = np.array([float(x.split(",")[0]) for x in rader if x.split(",")[0].strip() not in ("", "N/A")])
    if len(t) < 3:
        return None
    d = np.diff(t)
    med = np.median(d)
    return {"bildrutor": len(t), "fps": round(1 / med, 2), "luckor": int(np.sum(d > 1.5 * med)),
            "storsta_lucka_ms": round(float(d.max()) * 1000)}


def kontrollera(mapp, lm, ref):
    fw, fx, fy = ref
    slate, nr = mapp.name.rsplit("_", 1)
    # bara telefonfilen som hör till just den här tagningen (en hängd inspelning kan ha hamnat i fel mapp)
    movs = sorted(mapp.glob(f"{slate}_{int(nr)}_iPhone.mov"))
    vid = movs[0] if movs else (mapp / "video.mp4" if (mapp / "video.mp4").exists() else None)
    if vid is None:
        return {"tagning": mapp.name, "fel": "ingen video"}, None
    fr = bilder(vid)
    H, W = fr.shape[1], fr.shape[2]
    g = [geo(lm, f) for f in fr]
    ok = [x for x in g if x]
    res = {"tagning": mapp.name, "video": vid.name, "sekunder": round(len(fr) / FPS, 1),
           "ansikte_andel": round(len(ok) / max(1, len(fr)), 3)}
    if ok:
        cx = np.array([x["cx"] for x in ok]); cy = np.array([x["cy"] for x in ok]); w = np.array([x["w"] for x in ok])
        res.update({"ansikte_bredd_andel": round(float(np.median(w)) / W, 3),
                    "ansikte_mitt": [round(float(np.median(cx)) / W, 3), round(float(np.median(cy)) / H, 3)],
                    "flytt_px_sd": round(float(np.hypot(cx.std(), cy.std())) * 1080 / W, 1)})
        side = np.median(w) / fw
        x0, y0 = np.median(cx) - fx * side, np.median(cy) - fy * side
        utanfor = max(0, -x0) + max(0, x0 + side - W) + max(0, -y0) + max(0, y0 + side - H)
        res["utsnitt"] = {"sida_andel_av_bredd": round(float(side / W), 2),
                          "utanfor_andel": round(float(utanfor / side), 3)}
        skarpa, ljus, bak = [], [], []
        prev = None
        for f, x in zip(fr, g):
            gr = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if x:
                b = [int(v) for v in x["box"]]
                yta = gr[max(0, b[1]):b[3], max(0, b[0]):b[2]]
                if yta.size:
                    skarpa.append(cv2.Laplacian(yta, cv2.CV_64F).var())
                    ljus.append(yta.mean())
            mask = np.ones_like(gr, bool)
            if x:
                b = [int(v) for v in x["box"]]
                bw, bh = b[2] - b[0], b[3] - b[1]
                mask[max(0, b[1] - bh // 2):, max(0, b[0] - bw):b[2] + bw] = False  # ansikte, hår, axlar, kropp
            if prev is not None:
                bak.append(float(np.abs(gr.astype(np.int16) - prev.astype(np.int16))[mask].mean()))
            prev = gr
        res.update({"skarpa": round(float(np.median(skarpa)), 1) if skarpa else None,
                    "ljus": round(float(np.median(ljus)), 1) if ljus else None,
                    "ljus_sd_inom": round(float(np.std(ljus)), 1) if ljus else None,
                    "bakgrund_rorelse": round(float(np.percentile(bak, 95)), 2) if bak else None})
    a = ljud(vid)
    res["ljud"] = ljudmatt(a)
    csvs = sorted(mapp.glob(f"{slate}_{int(nr)}_iPhone.csv"))
    res["synk"] = sync(csvs[0], a) if csvs and movs and len(a) else None
    res["rutor"] = tappade(vid)
    mitt = fr[len(fr) // 2]
    return res, cv2.resize(mitt, (180, int(180 * H / W)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dag = Path(sys.argv[1])
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(MODELL)), num_faces=1))
    ref = referens(lm)
    print(f"referens: ansiktet {ref[0]:.3f} av rutan, mitt ({ref[1]:.3f}, {ref[2]:.3f})", flush=True)
    alla, ark = [], []
    for m in sorted(p for p in dag.iterdir() if p.is_dir() and (p / "info.json").exists()):
        r, bild = kontrollera(m, lm, ref)
        alla.append(r)
        if bild is not None:
            cv2.putText(bild, m.name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            ark.append(bild)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    (dag / "kontroll.json").write_text(json.dumps(alla, indent=2, ensure_ascii=False), "utf-8")
    if ark:
        h = max(b.shape[0] for b in ark)
        ark = [cv2.copyMakeBorder(b, 0, h - b.shape[0], 0, 0, cv2.BORDER_CONSTANT) for b in ark]
        rader = [np.hstack(ark[i:i + 7] + [np.zeros_like(ark[0])] * (7 - len(ark[i:i + 7]))) for i in range(0, len(ark), 7)]
        cv2.imwrite(str(dag / "kontroll_ark.jpg"), np.vstack(rader))
    print("sparat", dag / "kontroll.json", flush=True)


if __name__ == "__main__":
    main()
