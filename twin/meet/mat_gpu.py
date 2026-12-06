"""Hur röst, ansikte och hjärna delar grafikkortet (research/stacken-under-huven-2026-12-06.md, steg 1).

Kör röstens /say_stream, ansiktets /stream och hjärnans strömmande svar mot de körande tjänsterna, ensamma och
samtidigt, och mäter röstens första ljud och RTF, ansiktets tid per block (0,4 s ljud) och hjärnans token/s.

  python twin/meet/mat_gpu.py [--varv 3] [--fall alla|ensam|rost+ansikte|rost+hjarna|alla3]
"""
import argparse
import http.client
import json
import statistics as st
import struct
import threading
import time
import urllib.request

ROST = ("127.0.0.1", 8797)
ANSIKTE = ("127.0.0.1", 8794)
HJARNA = "http://127.0.0.1:1234/v1/chat/completions"
TEXT = ("Everything runs locally on one graphics card at home, so the voice, the face and the brain all share it, "
        "and that is exactly why the order of the work matters so much for how fast I can answer you.")
SR = 24000
BLOCK = int(0.4 * SR) * 2


def rost(text=TEXT):
    c = http.client.HTTPConnection(*ROST, timeout=120)
    t0 = time.perf_counter()
    c.request("POST", "/say_stream?humor=neutral", text.encode("utf-8"))
    r = c.getresponse()
    forsta, n = None, 0
    while True:
        h = r.read(4)
        if len(h) < 4:
            break
        ln = struct.unpack("<I", h)[0]
        b = r.read(ln)
        if len(b) < ln:
            break
        forsta = forsta or time.perf_counter() - t0
        n += len(b)
    tid = time.perf_counter() - t0
    c.close()
    ljud = n / 2 / SR
    return {"forsta": forsta, "rtf": tid / ljud if ljud else None, "ljud": ljud}


def ansikte(sek=8.0, sid="matgpu"):
    """Tal-liknande ljud (brus med varierande nivå) i block om 0,4 s, som face_worker skickar det."""
    import numpy as np
    rng = np.random.default_rng(1)
    t = np.arange(int(sek * SR)) / SR
    a = (rng.standard_normal(len(t)) * 3000 * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.int16).tobytes()
    tider = []
    state = {"c": 0}
    forsta = BLOCK + int(0.28 * SR) * 2
    bitar = [a[:forsta]] + [a[i:i + BLOCK] for i in range(forsta, len(a), BLOCK)]
    for i, b in enumerate(bitar):
        q = urllib.parse.urlencode({"sid": sid, "state": json.dumps(state), "final": "1" if i == len(bitar) - 1 else "0",
                                    "w": 600, "q": 82})
        c = http.client.HTTPConnection(*ANSIKTE, timeout=60)
        t0 = time.perf_counter()
        c.request("POST", "/stream?" + q, b)
        r = c.getresponse()
        r.read()
        tider.append(time.perf_counter() - t0)
        c.close()
    return {"block_ms": [round(x * 1000) for x in tider]}


def hjarna(stopp, ut):
    """Strömmar långa svar tills stopp sätts; samlar token/s."""
    while not stopp.is_set():
        body = {"model": "robin-hjarna", "stream": True, "max_tokens": 400, "temperature": 0.7,
                "messages": [{"role": "user", "content": "Write a long, detailed story about a lighthouse keeper."}]}
        req = urllib.request.Request(HJARNA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0, n = time.perf_counter(), 0
        with urllib.request.urlopen(req, timeout=120) as r:
            for rad in r:
                if stopp.is_set():
                    break
                if rad.startswith(b"data: ") and b"content" in rad:
                    n += 1
        ut.append(n / (time.perf_counter() - t0))


def kor_fall(namn, varv):
    stopp, tps = threading.Event(), []
    trad_h = None
    if "hjarna" in namn or namn == "alla3":
        trad_h = threading.Thread(target=hjarna, args=(stopp, tps), daemon=True)
        trad_h.start()
        time.sleep(1.0)
    rr, aa = [], []
    for _ in range(varv):
        if namn in ("ensam_rost", "rost+hjarna"):
            rr.append(rost())
        elif namn == "ensam_ansikte":
            aa.append(ansikte())
        else:  # röst och ansikte samtidigt
            res = {}
            ta = threading.Thread(target=lambda: res.setdefault("a", ansikte()))
            ta.start()
            rr.append(rost())
            ta.join()
            aa.append(res["a"])
    stopp.set()
    if trad_h:
        trad_h.join(timeout=30)
    rad = {"fall": namn}
    if rr:
        rad["rost_forsta_s"] = round(st.median(r["forsta"] for r in rr), 3)
        rad["rost_rtf"] = round(st.median(r["rtf"] for r in rr), 3)
    if aa:
        b = [x for a in aa for x in a["block_ms"][1:]]
        rad["ansikte_block_ms_median"] = round(st.median(b))
        rad["ansikte_block_ms_p95"] = round(sorted(b)[int(len(b) * 0.95)])
        rad["ansikte_forsta_ms"] = round(st.median(a["block_ms"][0] for a in aa))
    if tps:
        rad["hjarna_tok_s"] = round(st.median(tps), 1)
    return rad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--varv", type=int, default=3)
    ap.add_argument("--fall", default="alla")
    ap.add_argument("--ut", default=None)
    a = ap.parse_args()
    fall = ["ensam_rost", "ensam_ansikte", "rost+ansikte", "rost+hjarna", "alla3"] if a.fall == "alla" else a.fall.split(",")
    rost("Warm up.")
    rader = []
    for f in fall:
        r = kor_fall(f, a.varv)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        rader.append(r)
    if a.ut:
        with open(a.ut, "w", encoding="utf-8") as fh:
            json.dump(rader, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    import urllib.parse  # noqa: F401
    main()
