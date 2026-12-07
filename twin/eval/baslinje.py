"""Baslinje före/efter för utvecklingsplanen (twin/eval/UTVECKLINGSPLAN.md). Samma mätning före och efter varje steg.

  ansikte  Riktiga Robins ljud ur LLF-tagningarna går genom den levande ansiktsservern (:8794) precis som appen gör
           (lyssna först, sedan tal i bitar om 0,4 s med lev=1). Tvillingens ansikte jämförs med Robins riktiga video
           av samma ljud: munöppning, mun-ljud, mun mot riktiga munnen, nickar, vridning, blinkningar, läppslut på
           m/b/p, och hur mycket ljud ansiktet vill ha innan första talbilden.
  rt       Fasta frågor mot /api/rt (test, sparas inte): första ljud, första riktiga ord, frysningar, luckor i talet,
           serverns egna tider (hjärnans första token, röstens första ljud) ur brain/data/rt_logg.jsonl.
  logg     Riktiga samtal ur rt_logg: tystnad efter användaren -> första ljud+bild.
  jamfor   Två körningar sida vid sida.

Allt hamnar i twin/private/baslinje/<namn>/ (gitignorerat: Robins ansikte och röst).

  brain/.venv/Scripts/python.exe twin/eval/baslinje.py ansikte <namn> [--klipp minne,mbp,en]
  brain/.venv/Scripts/python.exe twin/eval/baslinje.py rt <namn> [--varv 2]
  brain/.venv/Scripts/python.exe twin/eval/baslinje.py logg <namn> [--dagar 7]
  brain/.venv/Scripts/python.exe twin/eval/baslinje.py jamfor <namn1> <namn2>
"""
import base64
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np

ROBIN = Path("C:/Users/robin/Documents/robin")
TWIN = ROBIN / "twin"
UT = TWIN / "private" / "baslinje"
LLF = TWIN / "private" / "livelinkface" / "2026-12-07"
FACE = ("127.0.0.1", 8794)
APP = "http://127.0.0.1:8790"
SR, FPS, BIT = 24000, 25, 9600  # appens block: 0,4 s ljud (960 prov per bild)
# (namn, tagning, start_s, slut_s, språk). Hålls utanför all träning: "Berätta ett minne" är LLF-testet.
KLIPP = [("minne", "fritt_sv_minne_01", 5, 45, "sv"), ("mbp", "mbp_ord_01", 0, 30, "sv"),
         ("en", "fritt_en_01", 5, 35, "en")]
FRAGOR = [("kort", "Tack, det var snällt!"), ("kort", "Okej."),
          ("vanlig", "Vad gjorde du i helgen?"), ("vanlig", "Hur mår du idag, egentligen?"),
          ("lang", "Berätta hur du bygger din digitala tvilling, steg för steg."),
          ("minne", "Vad heter dina barn och vad gillar de att göra?"),
          ("en", "What are you working on right now?")]


def ffmpeg(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True)


# ---------- ansiktsmått ----------

def landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    return mp, vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(TWIN / "gaussian" / "face_landmarker.task")),
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True))


def spar(mp4: Path, lm=None) -> dict:
    """Per bild (25 fps): jawOpen, nick (pitch), vridning (yaw), blink, och ljudets energi (dB) per bild."""
    import cv2
    mp, lm = lm or landmarker()
    cap = cv2.VideoCapture(str(mp4))
    jaw, pit, yaw, bl = [], [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f[:, :, ::-1])))
        if not r.face_landmarks:
            jaw.append(np.nan), pit.append(np.nan), yaw.append(np.nan), bl.append(np.nan)
            continue
        bs = {b.category_name: b.score for b in r.face_blendshapes[0]}
        M = np.array(r.facial_transformation_matrixes[0])[:3, :3]
        yaw.append(np.degrees(np.arctan2(-M[2, 0], np.hypot(M[2, 1], M[2, 2]))))
        pit.append(np.degrees(np.arctan2(M[2, 1], M[2, 2])))
        jaw.append(bs["jawOpen"])
        bl.append((bs["eyeBlinkLeft"] + bs["eyeBlinkRight"]) / 2)
    cap.release()
    a = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True).stdout
    a = np.frombuffer(a, np.float32)
    hop = 16000 // FPS
    n = len(jaw)
    env = np.array([20 * np.log10(np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2) + 1e-9)) if (i + 1) * hop <= len(a)
                    else -90.0 for i in range(n)])
    return {k: np.array(v, float) for k, v in (("jaw", jaw), ("pitch", pit), ("yaw", yaw), ("blink", bl), ("env", env))}


def bast_r(x, y, maxlag=4):
    """Högsta korrelationen inom +-maxlag bilder (positivt lag = y efter x) och vilket lag."""
    best = (-2.0, 0)
    for L in range(-maxlag, maxlag + 1):
        a, b = (x[:len(x) - L], y[L:]) if L >= 0 else (x[-L:], y[:len(y) + L])
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum() > 20:
            r = float(np.corrcoef(a[m], b[m])[0, 1])
            best = max(best, (r, L))
    return round(best[0], 3), best[1]


def matt(s: dict) -> dict:
    ok = ~np.isnan(s["jaw"])
    j, e = s["jaw"], s["env"]
    tal = ok & (e > np.percentile(e, 30) + 10)  # bilder med tal (10 dB över bruset)
    b = np.nan_to_num(s["blink"])
    blink = int(np.sum((b[1:] > 0.5) & (b[:-1] <= 0.5)))
    p = s["pitch"][ok]
    hp = p - np.convolve(p, np.ones(25) / 25, "same")  # nickar: utan långsam hållning
    min_ = len(j) / FPS / 60
    return {"bilder": int(len(j)), "ansikte_hittat": round(float(ok.mean()), 3),
            "mun_medel": round(float(np.nanmean(j)), 4), "mun_sd": round(float(np.nanstd(j)), 4),
            "mun_tal_medel": round(float(j[tal].mean()), 4) if tal.any() else None,
            "mun_ljud_r": bast_r(e, j)[0], "mun_ljud_lag": bast_r(e, j)[1],
            "nick_sd": round(float(np.std(hp)), 3), "vrid_sd": round(float(np.nanstd(s["yaw"])), 3),
            "blink_per_min": round(blink / min_, 1) if min_ else None}


# ---------- ansikte: riktiga Robins ljud genom den levande ansiktsservern ----------

def face_call(conn, path, q, body=b""):
    conn.request("POST", path + "?" + urllib.parse.urlencode(q), body)
    r = conn.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"{path}: {r.status}")
    n = int.from_bytes(data[:4], "little") if data else 0
    out, off = [], 4
    for _ in range(n):
        ln = int.from_bytes(data[off:off + 4], "little")
        out.append(data[off + 4:off + 4 + ln])
        off += 4 + ln
    return out


def tvilling_klipp(pcm: bytes, td: Path, w=720):
    """Som appens levande session: 2 s lyssnande (tyst), sedan talet i bitar om 0,4 s, sist final. Returnerar
    bilderna (i ordning, från talets början), hur mycket ljud som gick in före första talbilden, och tider."""
    sid = "baslinje_" + uuid.uuid4().hex[:8]
    conn = http.client.HTTPConnection(*FACE, timeout=120)
    q = {"sid": sid, "state": "0", "final": "0", "w": w, "lev": "1"}
    tyst = b"\0" * BIT * 2
    for _ in range(5):
        face_call(conn, "/lyssna", q, tyst)
    bilder, fore_ljud, ms = [], None, []
    for i in range(0, len(pcm), BIT * 2):
        bit = pcm[i:i + BIT * 2]
        sista = i + BIT * 2 >= len(pcm)
        t = time.perf_counter()
        fr = face_call(conn, "/stream", {**q, "final": "1" if sista else "0"}, bit)
        ms.append((time.perf_counter() - t) * 1000)
        if fr and fore_ljud is None:
            fore_ljud = (i + len(bit)) / 2 / SR
        bilder += fr
    try:
        face_call(conn, "/lyssna", {**q, "final": "1", "lev": "0"}, b"")  # släpper sessionen
    except Exception:  # noqa: BLE001
        pass
    conn.close()
    return bilder, fore_ljud, ms


def skriv_video(bilder, pcm: bytes, ut: Path):
    td = Path(tempfile.mkdtemp(prefix="baslinje_"))
    for k, b in enumerate(bilder):
        (td / f"{k:06d}.jpg").write_bytes(b)
    behov = len(bilder) * 960 * 2
    ljud = (pcm + b"\0" * behov)[:behov]
    import wave
    with wave.open(str(td / "a.wav"), "wb") as wv:
        wv.setnchannels(1), wv.setsampwidth(2), wv.setframerate(SR)
        wv.writeframes(ljud)
    ffmpeg("-framerate", FPS, "-i", td / "%06d.jpg", "-i", td / "a.wav", "-c:v", "libx264", "-crf", 18,
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", ut)


def lappslut(mp4: Path, sprak: str) -> dict:
    r = subprocess.run([str(ROBIN / "brain/.venv/Scripts/python.exe"), str(TWIN / "app/lappsynk.py"), str(mp4),
                        "--sprak", sprak], capture_output=True, text=True, encoding="utf-8")
    m = re.search(r"\{.*\}", r.stdout, re.S)
    if not m:
        return {"fel": (r.stderr or r.stdout)[-300:]}
    d = json.loads(m.group(0))
    return {k: d.get(k) for k in ("forskjutning_ms", "korrelation", "lappslut_mbp", "mbp_ord")}


def ansikte(namn, klipp):
    ut = UT / namn
    ut.mkdir(parents=True, exist_ok=True)
    lm = landmarker()
    res = {}
    for kn, tag, a, b, sprak in KLIPP:
        if kn not in klipp:
            continue
        slate, nr = tag.rsplit("_", 1)
        mov = LLF / tag / f"{slate}_{int(nr)}_iPhone.mov"
        riktig = UT / f"riktig_{kn}.mp4"  # samma för alla körningar
        if not riktig.exists():
            ffmpeg("-ss", a, "-to", b, "-i", mov, "-vf", f"fps={FPS},scale=540:-2", "-c:v", "libx264", "-crf", 18,
                   "-c:a", "aac", "-ar", SR, "-ac", 1, riktig)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-to", str(b), "-i", str(mov), "-vn", "-ac", "1",
                              "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True).stdout
        t = time.perf_counter()
        bilder, fore, ms = tvilling_klipp(pcm, ut)
        tid = time.perf_counter() - t
        mp4 = ut / f"tvilling_{kn}.mp4"
        skriv_video(bilder, pcm, mp4)
        st, sr_ = spar(mp4, lm), spar(riktig, lm)
        n = min(len(st["jaw"]), len(sr_["jaw"]))
        d = {"tvilling": matt(st), "riktig": matt(sr_),
             "mun_mot_riktig_r": bast_r(sr_["jaw"][:n], st["jaw"][:n], 6)[0],
             "mun_mot_riktig_lag": bast_r(sr_["jaw"][:n], st["jaw"][:n], 6)[1],
             "ljud_fore_forsta_bild_s": fore, "block_ms_median": round(float(np.median(ms)), 1),
             "block_ms_p95": round(float(np.percentile(ms, 95)), 1), "realtid_x": round(len(pcm) / 2 / SR / tid, 2)}
        d["tvilling"]["lapp"] = lappslut(mp4, sprak)
        if not (UT / f"riktig_{kn}_lapp.json").exists():
            (UT / f"riktig_{kn}_lapp.json").write_text(json.dumps(lappslut(riktig, sprak)), encoding="utf-8")
        d["riktig"]["lapp"] = json.loads((UT / f"riktig_{kn}_lapp.json").read_text(encoding="utf-8"))
        res[kn] = d
        print(kn, json.dumps(d, ensure_ascii=False), flush=True)
    # sida vid sida för ögat (riktig | tvilling), första klippet
    for kn in res:
        ffmpeg("-i", UT / f"riktig_{kn}.mp4", "-i", ut / f"tvilling_{kn}.mp4", "-filter_complex",
               "[0:v]scale=-2:540[a];[1:v]scale=-2:540[b];[a][b]hstack", "-map", "1:a", "-c:v", "libx264", "-crf", 20,
               "-shortest", ut / f"sida_vid_sida_{kn}.mp4")
    spara(namn, "ansikte", res)


# ---------- rt: hela kedjan med fasta frågor ----------

def rt_en(text, sprak):
    req = urllib.request.Request(APP + "/api/rt", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"text": text, "vem": "robin", "test": True, "sprak": sprak}).encode())
    t0 = time.perf_counter()
    start_wall = time.time()
    pak, svar = [], ""
    with urllib.request.urlopen(req, timeout=180) as r:
        for rad in r:
            ev = json.loads(rad)
            if ev.get("type") == "av":
                a = np.frombuffer(base64.b64decode(ev.get("audio") or ""), np.int16).astype(np.float32) / 32768
                pak.append((time.perf_counter() - t0, a, len(ev.get("frames") or [])))
            elif ev.get("type") == "text":
                svar += ev.get("delta", "")
    if not pak:
        return {"text": text, "fel": "inget ljud"}
    # uppspelning som live.html: start när 0,5 s finns, sedan paket för paket; tom buffert = frysning
    buf, i, start = 0.0, 0, None
    while i < len(pak) and buf < 0.5:
        buf += pak[i][2] / FPS
        start = pak[i][0]
        i += 1
    klocka, frys = start + buf, []
    for t, _, nb in pak[i:]:
        if t > klocka:
            frys.append(t - klocka)
            klocka = t
        klocka += nb / FPS
    ljud = np.concatenate([p[1] for p in pak])
    hop = SR // 100
    db = 20 * np.log10(np.sqrt(np.mean(ljud[:len(ljud) // hop * hop].reshape(-1, hop) ** 2, 1)) + 1e-9)
    tal = db > max(-45, np.percentile(db, 95) - 35)
    idx = np.flatnonzero(tal)
    luckor = []
    if len(idx):
        steg = np.diff(idx)
        luckor = [round(float(s) / 100, 2) for s in steg if s > 45]  # tystnad > 0,45 s mitt i talet
    forsta_tal = None
    acc = 0
    for t, a, _ in pak:  # när kom det första hörbara ljudet (inte tystnad) fram
        if len(a) and np.sqrt(np.mean(a ** 2)) > 0.01:
            forsta_tal = round(t, 3)
            break
    return {"text": text, "start": start_wall, "svar": svar[:200], "forsta_paket_s": round(pak[0][0], 3),
            "forsta_hörbara_s": forsta_tal, "uppspelning_start_s": round(start, 3),
            "frysningar": len(frys), "frys_s": round(sum(frys), 3), "luckor_over_045": luckor,
            "tal_s": round(len(ljud) / SR, 2), "klart_s": round(pak[-1][0], 2)}


def server_marks(rader):
    """Serverns egna tider för de här svaren (rt_logg, samma text, startad inom 5 s)."""
    p = ROBIN / "brain" / "data" / "rt_logg.jsonl"
    logg = [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines()[-400:] if r.strip()]
    for d in rader:
        for r in reversed(logg):
            if r.get("typ") == "svar" and r.get("text") == d["text"] and abs(r.get("start", 0) - d.get("start", 0)) < 5:
                m = r.get("marks", {})
                d["server"] = {k: m.get(k) for k in ("first_token", "hj_hamtning", "hj_llm_forsta_bit", "fras1_ut",
                                                     "rost_forsta", "first_audio", "first_av", "ljud_fore_bild_s",
                                                     "llm_klar")}
                d["kvitto"] = r.get("kvitto")
                break


def rt(namn, varv):
    rader = []
    for v in range(varv):
        for typ, q in FRAGOR:
            d = rt_en(q, "en" if typ == "en" else "sv")
            d["typ"] = typ
            rader.append(d)
            print(f"{typ:7s} första hörbara {d.get('forsta_hörbara_s')} s, frysningar {d.get('frysningar')}, "
                  f"luckor {d.get('luckor_over_045')}  {q}", flush=True)
            time.sleep(1.5)
    time.sleep(2)
    server_marks(rader)
    spara(namn, "rt", {"rader": rader, "sammanfattning": sammanfatta_rt(rader)})


def sammanfatta_rt(rader):
    out = {}
    for typ in sorted({r["typ"] for r in rader}) + ["alla"]:
        rr = [r for r in rader if "fel" not in r and (typ == "alla" or r["typ"] == typ)]
        med = lambda xs: round(float(np.median(xs)), 3) if xs else None  # noqa: E731
        out[typ] = {"n": len(rr), "forsta_hörbara_s": med([r["forsta_hörbara_s"] for r in rr if r["forsta_hörbara_s"]]),
                    "forsta_paket_s": med([r["forsta_paket_s"] for r in rr]),
                    "frysningar_per_svar": round(sum(r["frysningar"] for r in rr) / max(1, len(rr)), 2),
                    "luckor_per_svar": round(sum(len(r["luckor_over_045"]) for r in rr) / max(1, len(rr)), 2),
                    "storsta_lucka_s": max([max(r["luckor_over_045"] or [0]) for r in rr] or [0]),
                    "first_token_s": med([r["server"]["first_token"] for r in rr if r.get("server", {}).get("first_token")]),
                    "rost_forsta_s": med([r["server"]["rost_forsta"] for r in rr if r.get("server", {}).get("rost_forsta")])}
    return out


# ---------- logg: riktiga samtal ----------

def logg(namn, dagar):
    p = ROBIN / "brain" / "data" / "rt_logg.jsonl"
    rader = [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]
    gr = time.time() - dagar * 86400
    s = [r for r in rader if r.get("typ") == "svar" and r.get("turslut") and r.get("start", 0) > gr]
    v = [(r["turslut"].get("tystnad_ms", 0) / 1000 + (r.get("marks", {}).get("first_av") or 0)) for r in s]
    t = [r["turslut"].get("tystnad_ms", 0) / 1000 for r in s]
    ft = [r.get("marks", {}).get("first_token") for r in s if r.get("marks", {}).get("first_token")]
    pct = lambda x, q: round(float(np.percentile(x, q)), 3) if x else None  # noqa: E731
    res = {"svar": len(s), "dagar": dagar,
           "tystnad_till_forsta_ljud_s": {"median": pct(v, 50), "p90": pct(v, 90)},
           "tystnad_fore_turslut_s": {"median": pct(t, 50), "p90": pct(t, 90)},
           "first_token_s": {"median": pct(ft, 50), "p90": pct(ft, 90)}}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    spara(namn, "logg", res)


def spara(namn, del_, res):
    ut = UT / namn
    ut.mkdir(parents=True, exist_ok=True)
    f = ut / "resultat.json"
    alla = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    alla[del_] = res
    alla["tid"] = time.strftime("%Y-%m-%d %H:%M")
    alla.setdefault("miljo", {k: v for k, v in os.environ.items() if k.startswith(("AF_", "TWIN_", "VOX_"))})
    f.write_text(json.dumps(alla, indent=1, ensure_ascii=False), encoding="utf-8")
    print("sparat", f, flush=True)


def platta(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(platta(v, f"{pre}{k}."))
        elif isinstance(v, (int, float)) or v is None:
            out[pre + k] = v
    return out


def jamfor(a, b):
    A = platta(json.loads((UT / a / "resultat.json").read_text(encoding="utf-8")))
    B = platta(json.loads((UT / b / "resultat.json").read_text(encoding="utf-8")))
    print(f"{'mått':58s}{a:>14s}{b:>14s}")
    for k in A:
        if k in B and not k.startswith("rt.rader") and A[k] != B[k]:
            print(f"{k:58s}{str(A[k]):>14s}{str(B[k]):>14s}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    arg = sys.argv[1:]
    opt = lambda n, d: arg[arg.index(n) + 1] if n in arg else d  # noqa: E731
    if not arg:
        sys.exit(__doc__)
    if arg[0] == "ansikte":
        ansikte(arg[1], opt("--klipp", "minne,mbp,en").split(","))
    elif arg[0] == "rt":
        rt(arg[1], int(opt("--varv", 2)))
    elif arg[0] == "logg":
        logg(arg[1], int(opt("--dagar", 7)))
    elif arg[0] == "jamfor":
        jamfor(arg[1], arg[2])
    else:
        sys.exit(__doc__)
