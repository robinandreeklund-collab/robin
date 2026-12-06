"""A/B: VoxCPM 2.0.3 (röstservern, 8797) mot ZONOS3-Mini (ggml-servern zonos3-server i WSL, 1919, talarinbäddning). Samma meningar (svenska ur
generera.py plus tre engelska) och samma referensklipp av Robin (ljud/referens_video.wav). Mäter tid till första ljud
(strömmande), total tid och röstlikhet med samma oberoende talarverifierare (WavLM) som jamfor.py, mot Robins riktiga
röst ur videon och Pocket. Klippen hamnar i ut/ab_voxcpm och ut/ab_zonos (gitignorerat, Robins röst), och ett
blindtest i blindtest_ab/ (nyckeln i en egen fil).

  ..\\.venv\\Scripts\\python.exe ab_zonos.py
"""
import base64
import json
import random
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent.parent
sys.path.insert(0, str(TWIN / "eval"))
import rostlikhet as rl  # noqa: E402

import generera  # noqa: E402

ENGELSKA = ["Everything runs locally on one graphics card, so nothing you say ever leaves this room.",
            "Honestly, the hardest bug was a timeout nobody noticed for a whole week.",
            "Hi! Nice to meet you. How has your day been so far?"]
MENINGAR = [("sv", t) for t in generera.MENINGAR] + [("en", t) for t in ENGELSKA]
REF = TWIN / "voice" / "ljud" / "referens_video.wav"


def voxcpm(text):
    t0 = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8797/say_stream?humor=neutral",
                                                      data=text.encode(), method="POST"), timeout=180)
    out, forsta, buf = [], None, b""
    while True:
        b = r.read(4096)
        if not b:
            break
        forsta = forsta or time.perf_counter() - t0
        buf += b
        while len(buf) >= 4 and len(buf) >= 4 + struct.unpack_from("<I", buf)[0]:
            n = struct.unpack_from("<I", buf)[0]
            out.append(np.frombuffer(buf[4:4 + n], "<i2").astype(np.float32) / 32767)
            buf = buf[4 + n:]
    return np.concatenate(out), 24000, forsta, time.perf_counter() - t0


REF_B64 = base64.b64encode(REF.read_bytes()).decode()


def zonos(text, sprak):
    body = json.dumps({"text": text, "language": "sv" if sprak == "sv" else "en_us", "stream": True,
                       "speaker_audio_base64": REF_B64, "speaker_mode": "embedding", "seed": 7}).encode()
    t0 = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1919/v2/generate", data=body,
                                                      headers={"Content-Type": "application/json"}), timeout=180)
    data, forsta = b"", None
    while True:
        b = r.read(8192)
        if not b:
            break
        forsta = forsta or time.perf_counter() - t0
        data += b
    data = data[:len(data) // 4 * 4]
    return np.frombuffer(data, "<f4").copy(), 44100, forsta, time.perf_counter() - t0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rad = {}
    for namn, fn in (("voxcpm", lambda s, t: voxcpm(t)), ("zonos", lambda s, t: zonos(t, s))):
        ut = HERE / "ut" / f"ab_{namn}"
        ut.mkdir(parents=True, exist_ok=True)
        fn("sv", "Hej, det här är en uppvärmning.")  # uppvärmning
        forsta, tot, rtf = [], [], []
        for i, (sprak, text) in enumerate(MENINGAR):
            w, sr, f, t = fn(sprak, text)
            sf.write(ut / f"{i}_{sprak}.wav", w, sr)
            forsta.append(f)
            tot.append(t)
            rtf.append(t / max(0.1, len(w) / sr))
            print(f"{namn:6s} [{sprak}] första {f:.2f} s, totalt {t:.2f} s för {len(w) / sr:.1f} s ljud: {text[:50]}",
                  flush=True)
        rad[namn] = {"forsta_median_s": round(float(np.median(forsta)), 2),
                     "rtf_median": round(float(np.median(rtf)), 2)}
    # röstlikhet mot Robins riktiga röst (samma som jamfor.py)
    video = TWIN / "private" / "video" / "inspelning_20261130_192402.mp4"
    meta = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
    v = rl.load(TWIN / "private" / "eval" / "rost" / "video.wav")
    real = []
    for sid, a, b in rl.speech_windows(meta):
        real += rl.chunks(v[int(a * rl.SR):int(b * rl.SR)])
    pocket = rl.chunks(rl.load(TWIN / "voice" / "ljud" / "robin_full_24k.wav"), skip=[(55, 80)])
    sv = rl.SV()
    ev, ep = np.stack([sv.emb(c) for c in real]), np.stack([sv.emb(c) for c in pocket])
    cv, cp = ev.mean(0) / np.linalg.norm(ev.mean(0)), ep.mean(0) / np.linalg.norm(ep.mean(0))
    for namn in rad:
        for sprak in ("sv", "en"):
            e = np.stack([sv.emb(rl.load(f)) for f in sorted((HERE / "ut" / f"ab_{namn}").glob(f"*_{sprak}.wav"))])
            rad[namn][f"likhet_{sprak}"] = round(float((np.mean(e @ cv) + np.mean(e @ cp)) / 2), 3)
    print(json.dumps(rad, ensure_ascii=False, indent=1))
    (HERE / "ut" / "ab_zonos.json").write_text(json.dumps(rad, ensure_ascii=False, indent=1), encoding="utf-8")
    # blindtest: varje mening som A och B i slumpad ordning
    bt = HERE / "blindtest_ab"
    shutil.rmtree(bt, ignore_errors=True)
    bt.mkdir()
    nyckel, rng = {}, random.Random(11)
    for i, (sprak, _) in enumerate(MENINGAR):
        ordning = ["voxcpm", "zonos"]
        rng.shuffle(ordning)
        for bokstav, namn in zip("AB", ordning):
            w, sr = sf.read(HERE / "ut" / f"ab_{namn}" / f"{i}_{sprak}.wav")
            sf.write(bt / f"{i + 1}_{bokstav}.wav", w, sr)
        nyckel[str(i + 1)] = dict(zip("AB", ordning))
    (HERE / "blindtest_ab_nyckel.json").write_text(json.dumps(nyckel, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
