"""Mäter realtidskedjan (/api/rt) som webbläsaren upplever den: när kommer första ljud+bild, och hur länge
står uppspelningen still (hack) om den startar efter BUFFER_S ljud, som live.html gör.

  brain\\.venv\\Scripts\\python.exe twin\\app\\test_rt.py "Berätta vad du gjorde i helgen."
"""
import base64
import json
import sys
import time
import urllib.request

import os
BUFFER_S = float(os.environ.get("BUFFER_S", 0.5))  # som live.html
URL = "http://127.0.0.1:8790/api/rt"


def run(text):
    req = urllib.request.Request(URL, data=json.dumps({"text": text, "vem": "robin", "frame": 0, "test": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    arrivals = []  # (tid, ljudlängd)
    reply = ""
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            ev = json.loads(line)
            if ev.get("type") == "av":
                n = len(base64.b64decode(ev["audio"])) // 2 if ev.get("audio") else 0
                arrivals.append((time.perf_counter() - t0, n / ev.get("sr", 24000) if n else len(ev["frames"]) / 25))
            elif ev.get("type") == "text":
                reply += ev.get("delta", "")
    if not arrivals:
        print("inget ljud kom")
        return
    # Simulera uppspelningen: starta när BUFFER_S ljud finns, sedan bit efter bit; tom buffert = hack.
    buf, i, start = 0.0, 0, None
    while i < len(arrivals) and buf < BUFFER_S:
        buf += arrivals[i][1]
        start = arrivals[i][0]
        i += 1
    clock = start + buf  # när det som finns tar slut
    gaps = []
    for t, d in arrivals[i:]:
        if t > clock:
            gaps.append(t - clock)
            clock = t
        clock += d
    audio = sum(d for _, d in arrivals)
    print(f"första ljud+bild {arrivals[0][0]:.2f} s, uppspelning startar {start:.2f} s, {audio:.1f} s tal i "
          f"{len(arrivals)} bitar, hack: {len(gaps)} st, totalt {sum(gaps):.2f} s "
          f"({', '.join(f'{g:.2f}' for g in gaps) or '-'})")
    print(f"   svar: {reply[:90]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for text in sys.argv[1:] or ["Hej! Berätta lite om vad du gjorde i helgen.",
                                 "Vad tycker du om att cykla ner till sjön på lördag?"]:
        run(text)
