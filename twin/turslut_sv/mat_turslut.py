"""Turslutet i appen, hela vägen (lyssna.py via /api/listen): Robins riktiga turer ur intervjuläget som modellen inte
tränats på spelas upp i realtid (bitar om 100 ms), följda av tystnad. Mäter tystnaden innan turen räknades som slut,
och om den räknades som slut för tidigt (avklippta turer: ska INTE avslutas förrän efter LONG_MS).

  brain/.venv/Scripts/python.exe twin/turslut_sv/mat_turslut.py [--antal 40] [--etikett med]
"""
import argparse
import glob
import http.client
import json
import random
import statistics as st
import sys
import time
import uuid
import wave
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parents[1]
TEST_DAGAR = {"2026-12-01", "2026-12-03"}  # aldrig i träningen (trana.py --robin-dagar)


def skicka(sid, pcm: bytes, final=False):
    c = http.client.HTTPConnection("127.0.0.1", 8790, timeout=30)
    c.request("POST", f"/api/listen?sid={sid}&sr=48000&sprak=sv&final={int(final)}", pcm,
              {"Content-Type": "application/octet-stream"})
    return json.loads(c.getresponse().read())


def kor(w16: np.ndarray, max_tyst_s=2.5):
    sid = uuid.uuid4().hex[:12]
    bit = 4800  # 100 ms i 48 kHz
    t0 = None
    for i in range(0, len(w16), bit):
        s = skicka(sid, w16[i:i + bit].tobytes())
        time.sleep(0.1)
        if s.get("state") == "done":
            return {"for_tidigt_i_talet": True, "tystnad_ms": s.get("tystnad_ms"), "smart_p": s.get("smart_p"),
                    "text": s.get("text", "")}
    tyst = np.zeros(bit, np.int16).tobytes()
    for _ in range(int(max_tyst_s * 10)):
        s = skicka(sid, tyst)
        time.sleep(0.1)
        if s.get("state") == "done":
            return {"for_tidigt_i_talet": False, "tystnad_ms": s.get("tystnad_ms"), "smart_p": s.get("smart_p"),
                    "text": s.get("text", "")}
    skicka(sid, b"", True)
    return {"for_tidigt_i_talet": False, "tystnad_ms": None, "smart_p": None}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--antal", type=int, default=40)
    ap.add_argument("--etikett", default="med")
    a = ap.parse_args()
    filer = [f for f in sorted(glob.glob(str(TWIN / "voice" / "samtal" / "*" / "*.wav"))) if Path(f).parent.name in TEST_DAGAR]
    random.Random(0).shuffle(filer)
    g = json.loads((TWIN / "private" / "turslut_sv" / "robin.json").read_text(encoding="utf-8"))
    rng = random.Random(2)
    hela, kap = [], []
    for f in filer[: a.antal]:
        with wave.open(f) as h:
            w = np.frombuffer(h.readframes(h.getnframes()), np.int16)
        # filens egen tystnad efter talet bort (relativt filens nivå, som trana.py), annars räknades turen som slut
        # medan filen fortfarande spelades
        x = w.astype(np.float32) / 32768
        rms = np.sqrt(np.convolve(x ** 2, np.ones(480) / 480, "same"))
        e = np.flatnonzero(rms > 0.12 * np.percentile(rms, 95))
        w = w[: min(len(w), e[-1] + 1 + 2400)] if len(e) else w
        r = kor(w)
        hela.append(r["tystnad_ms"])
        print(f"hel  {r['tystnad_ms']} ms (smart {r['smart_p']})", flush=True)
        if g.get(f):  # samma tur avklippt vid en ordgräns: får inte räknas som slut på kort tystnad
            s = int((rng.choice(g[f]) + 0.03) * 48000)
            rk = kor(w[:s])
            kap.append(rk["tystnad_ms"])
            print(f"kap  {rk['tystnad_ms']} ms (smart {rk['smart_p']}) {rk.get('text', '')[:60]}", flush=True)
    h = [x for x in hela if x is not None]
    k = [x for x in kap if x is not None]
    res = {"etikett": a.etikett, "hela_median_ms": st.median(h) if h else None, "hela_under_400ms": sum(x < 400 for x in h),
           "hela_n": len(h), "kap_n": len(k), "kap_under_400ms": sum(x < 400 for x in k), "kap_median_ms": st.median(k) if k else None}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    ut = TWIN / "private" / "turslut_sv" / f"mat_{a.etikett}.json"
    ut.write_text(json.dumps({"res": res, "hela": hela, "kap": kap}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
