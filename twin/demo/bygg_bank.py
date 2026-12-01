"""Bygger MuseTalk-rörelsebanken av en inspelning från mobilens inspelningsläge (tidsmarkeringar per steg).

Banken (face_server.py) = tomgång (loopar) följd av gester och en referensbild, 25 bilder/s, 1080x1440 (3:4):
  tomgång  det lugnaste 12,6 s-fönstret ur LYSSNA-delarna: riktig video med stängd mun, blinkningar och små
           nickar, fram + baklänges så att den loopar sömlöst. Visas som den är när tvillingen är tyst.
  gester   Robins riktiga rörelser (namn som hjärnans verktyg "rorelse") och händerna sten, sax, pase.
           Varje klipp beskärs så att ansiktet ligger på samma plats och i samma storlek som i tomgången, i början
           och i slutet (beskärningen glider linjärt däremellan), så att skarvarna inte hoppar.
  ref      en pratbild med synliga tänder. MuseTalk läser hur munnen ser ut inuti från bildens "referenshalva";
           face_server.py byter tomgångsbildernas referens mot den här, så att munnen får riktiga tänder fast
           källan har stängd mun (så tränas MuseTalk: referensen är en annan bild ur samma video).

  brain\\.venv\\Scripts\\python.exe twin\\demo\\bygg_bank.py twin\\private\\video\\inspelning_<id>.mp4 twin\\demo\\private\\robin_v3.mp4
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
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")
FPS = 25
OW, OH = 1080, 1440          # 3:4, huvud och axlar med luft ovanför
EYE_Y = 0.36                 # ögonens höjd i bilden (relativt)
IDLE_S = 12.6
LYSSNA = ("lyssna_1", "lyssna_2")
PRATA = ("prata_dag", "prata_lugn", "prata_fritt", "prata_glad")
GESTER = ["hoger", "vanster", "upp", "ner", "luta", "nicka", "skaka"]
HANDER = ["sten", "sax", "pase"]
# namnen som hjärnans verktyg "rorelse" använder (brain/robin_brain/tools.py)
NAMN = {"hoger": "titta_hoger", "vanster": "titta_vanster", "upp": "titta_upp", "ner": "titta_ner",
        "luta": "luta_huvudet", "skaka": "skaka_huvudet"}
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=TASK), running_mode=vision.RunningMode.IMAGE, num_faces=1,
    output_face_blendshapes=True, output_facial_transformation_matrixes=True))


def probe(video):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height", "-of", "json", video], capture_output=True, text=True).stdout)
    return s["streams"][0]["width"], s["streams"][0]["height"]


def frames(video, t0, dur, w, h):
    """Bildrutor i full upplösning, 25 bilder/s med jämna steg, från t0."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", video,
                          "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def analyse(fr):
    """Ansiktet i full upplösning: ögonmitt (x, y), höjd (panna-haka), blendshapes, vridning, landmärken."""
    h, w = fr.shape[:2]
    small = cv2.resize(fr, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    r = _lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    p = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]])
    eyes = (p[33] + p[263]) / 2
    bs = {c.category_name: c.score for c in r.face_blendshapes[0]}
    ypr = Rotation.from_matrix(np.array(r.facial_transformation_matrixes[0])[:3, :3]).as_euler("yxz", degrees=True)
    return {"f": np.array([eyes[0], eyes[1], np.linalg.norm(p[152] - p[10])]), "bs": bs, "ypr": ypr, "p": p}


def face(fr):
    a = analyse(fr)
    return None if a is None else a["f"]


def steg(meta, sid):
    return next(s for s in meta["steg"] if s["id"] == sid)


def calmest(video, meta, w, h, ids):
    """Det 12,6 s långa fönstret där huvudet rör sig minst och början liknar slutet (loopen vänder där)."""
    best = None
    for sid in ids:
        s = steg(meta, sid)
        pts = []
        for i, fr in enumerate(frames(video, s["start"] + 0.5, s["slut"] - s["start"] - 0.5, w, h)):
            if i % 2 == 0:
                a = analyse(fr)
                # blinkningar och öppen mun räknas som "rörelse" bara vid vändpunkterna (de syns baklänges)
                pts.append(np.r_[a["f"], a["bs"].get("eyeBlinkLeft", 0), a["bs"].get("jawOpen", 0)] if a else [np.nan] * 5)
        pts = np.array(pts)
        n = int(IDLE_S * FPS / 2)
        for i in range(0, len(pts) - n, 3):
            win = pts[i:i + n]
            if np.isnan(win).any():
                continue
            fh = win[:, 2].mean()
            score = (win[:, :2].std(0).sum() / fh + 0.5 * np.abs(win[0, :2] - win[-1, :2]).sum() / fh
                     + 0.05 * (win[0, 3] + win[-1, 3]) + 0.1 * win[:, 4].mean())
            if best is None or score < best[0]:
                best = (score, s["start"] + 0.5 + i * 2 / FPS, sid, win[:, :3].mean(0))
        print(f"  {sid}: bästa hittills {best[2]} @ {best[1]:.1f} s (rörelse {best[0]:.3f})", flush=True)
    return best


def teeth_frame(video, meta, w, h):
    """Pratbilden där tänderna syns bäst: munnen lagom öppen, rakt fram, ögonen öppna, ljust och skarpt i munnen."""
    best = None
    for sid in PRATA:
        s = steg(meta, sid)
        for i, fr in enumerate(frames(video, s["start"] + 0.5, s["slut"] - s["start"] - 0.5, w, h)):
            if i % 3:
                continue
            a = analyse(fr)
            if a is None:
                continue
            jaw = a["bs"].get("jawOpen", 0)
            blink = max(a["bs"].get("eyeBlinkLeft", 0), a["bs"].get("eyeBlinkRight", 0))
            if not 0.12 <= jaw <= 0.35 or blink > 0.3 or abs(a["ypr"][0]) > 6 or abs(a["ypr"][1]) > 8:
                continue
            mask = np.zeros(fr.shape[:2], np.uint8)
            cv2.fillPoly(mask, [a["p"][INNER].astype(np.int32)], 255)
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            inside = gray[mask > 0]
            if inside.size < 200:
                continue
            x, y, bw, bh = cv2.boundingRect(a["p"][INNER].astype(np.int32))
            sharp = cv2.Laplacian(gray[y:y + bh, x:x + bw], cv2.CV_64F).var()
            score = np.percentile(inside, 90) + 0.05 * sharp - 30 * abs(jaw - 0.22)
            if best is None or score > best[0]:
                best = (score, s["start"] + 0.5 + i / FPS, fr.copy(), a["f"], jaw)
    print(f"tandreferens: {best[1]:.2f} s (mun {best[4]:.2f})", flush=True)
    return best


def main(video, out):
    sys.stdout.reconfigure(encoding="utf-8")
    meta = json.loads(Path(video).with_suffix(".json").read_text(encoding="utf-8"))
    w, h = probe(video)
    print("letar lugnaste tomgången i lyssnardelarna ...", flush=True)
    _, t_idle, sid, ref = calmest(video, meta, w, h, LYSSNA)
    # tomgångens ruta: hela bredden (3:4), ögonen på EYE_Y från toppen
    cw = min(w, h * OW / OH)
    ch = cw * OH / OW
    x0 = float(np.clip(ref[0] - cw / 2, 0, w - cw))
    y0 = float(np.clip(ref[1] - EYE_Y * ch, 0, h - ch))
    eye_rel = np.array([(ref[0] - x0) / cw, (ref[1] - y0) / cw])   # i bredder
    face_rel = ref[2] / cw
    print(f"tomgång: {sid} {t_idle:.1f}-{t_idle + IDLE_S:.1f} s, ruta {cw:.0f}x{ch:.0f} vid ({x0:.0f},{y0:.0f}), "
          f"ansikte {face_rel:.2f} av bredden", flush=True)

    def box_for(f):
        bw = f[2] / face_rel
        return np.array([f[0] - eye_rel[0] * bw, f[1] - eye_rel[1] * bw, bw])

    def cut(fr, b):
        bx, by, bw = b
        k = OW / bw
        M = np.array([[k, 0, -bx * k], [0, k, -by * k]], np.float32)
        return cv2.warpAffine(fr, M, (OW, OH), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "slow",
                            "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    idle = [cut(fr, (x0, y0, cw)) for fr in frames(video, t_idle, IDLE_S, w, h)]
    for fr in idle + idle[::-1]:
        enc.stdin.write(fr.tobytes())
    n_idle = 2 * len(idle)
    pos, gestures = n_idle, {}

    def segment(name, t0, t1):
        nonlocal pos
        frs = list(frames(video, t0, t1 - t0, w, h))
        fa = next((f for f in (face(x) for x in frs[:8]) if f is not None), None)
        fb = next((f for f in (face(x) for x in frs[::-1][:8]) if f is not None), None)
        if fa is None or fb is None:
            print(f"  {name}: hittar inget ansikte, hoppar över", flush=True)
            return
        ba, bb = box_for(fa), box_for(fb)
        for i, fr in enumerate(frs):
            a = i / max(1, len(frs) - 1)
            enc.stdin.write(cut(fr, ba * (1 - a) + bb * a).tobytes())
        gestures[name] = [pos, len(frs)]
        pos += len(frs)
        print(f"  {name}: {t0:.1f}-{t1:.1f} s, {len(frs)} bilder, skala {cw / ba[2]:.2f}", flush=True)

    print("gester ...", flush=True)
    for g in GESTER:
        s = steg(meta, f"gest_{g}_1")
        v = steg(meta, f"vila_{g}_1")
        segment(NAMN.get(g, g), s["start"] - 0.2, v["start"] + 1.2)
    for g in HANDER:
        s = steg(meta, f"hand_{g}_1")
        d = steg(meta, f"handner_{g}_1")
        segment(g, s["instruktion_start"] + 0.3, d["slut"])
    _, t_ref, fr_ref, f_ref, _ = teeth_frame(video, meta, w, h)
    ref_img = cut(fr_ref, box_for(f_ref))
    enc.stdin.write(ref_img.tobytes())
    ref_idx = pos
    pos += 1
    enc.stdin.close()
    enc.wait()
    cv2.imwrite(str(Path(out).with_name(Path(out).stem + "_tandref.jpg")), ref_img)
    manifest = {"fps": FPS, "idle": [0, n_idle], "bounds": list(range(0, n_idle + 1, FPS)), "gestures": gestures,
                "ref": ref_idx,
                "kalla": {"video": Path(video).name, "tomgang": [round(t_idle, 2), round(t_idle + IDLE_S, 2), sid],
                          "tandref_s": round(t_ref, 2)}}
    Path(out).with_suffix(".json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"klart: {out} ({pos} bilder, tomgång {n_idle}, gester {', '.join(gestures)}, tandreferens bild {ref_idx})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
