"""Hela kedjan som mobilen ser den: /api/rt med mobilens skärmstorlek. Mäter datamängd per bildruta, tid till första
ljud/bild och om ljudet hinner före uppspelningen (realtidsmarginal). Inget sparas i historiken (test).

  brain\\.venv\\Scripts\\python.exe twin\\app\\test_mobil.py
"""
import base64
import json
import sys
import time
import urllib.request

FRAGOR = ["Hej! Berätta lite om vad du gjorde i helgen.", "Kan du berätta en kort saga om en katt som kunde flyga?"]


def run(text, screen):
    body = json.dumps({"text": text, "vem": "robin", "test": True, "skarm": screen}).encode()
    req = urllib.request.Request("http://127.0.0.1:8790/api/rt", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    first_av, n_frames, jpg_bytes, audio_s, text_out = None, 0, 0, 0.0, ""
    worst = 0.0   # hur långt efter uppspelningen leveransen som mest låg (s)
    with urllib.request.urlopen(req, timeout=180) as r:
        for line in r:
            ev = json.loads(line)
            if ev.get("type") == "error":
                print("  FEL från servern:", ev.get("message"))
            if ev.get("type") == "text":
                text_out += ev.get("delta", "")
            if ev.get("type") == "av":
                now = time.time() - t0
                first_av = first_av or now
                fr = ev.get("frames") or []
                n_frames += len(fr)
                jpg_bytes += sum(len(base64.b64decode(f)) for f in fr)
                # uppspelningen börjar vid första paketet; paketet ska vara framme innan dess ljud ska spelas
                worst = max(worst, now - (first_av + audio_s))
                audio_s += len(base64.b64decode(ev.get("audio") or "")) / 2 / (ev.get("sr") or 24000)
    return first_av, n_frames, jpg_bytes, audio_s, worst, text_out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for name, screen in (("mobil", {"w": 412, "h": 960, "dpr": 2.6}), ("dator", {"w": 1600, "h": 900, "dpr": 1})):
        for q in FRAGOR[:1] if name == "dator" else FRAGOR:
            fa, n, b, a, worst, txt = run(q, screen)
            if fa is None:
                print(f"{name}: inget ljud/bild. Text: {txt[:120]!r}")
                continue
            print(f"{name}: första ljud+bild {fa:.2f} s, {n} bilder, {b / max(1, n) / 1024:.0f} kB/bild, "
                  f"{b / 1e6:.1f} MB för {a:.1f} s ({b * 8 / max(a, 0.1) / 1e6:.1f} Mbit/s), "
                  f"som mest {worst:.2f} s efter uppspelningen\n   {txt[:120]}")


if __name__ == "__main__":
    main()
