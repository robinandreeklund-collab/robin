"""Mäter hur lång tid minnet tar före varje svar (innan språkmodellen börjar), del för del (hamtning.py).

  brain\\.venv\\Scripts\\python.exe brain\\test_minneslatens.py
"""
import statistics
import sys

from robin_brain import hamtning
from robin_brain.memory import EMBED_CACHE
from robin_brain.twin import Twin

FRAGOR = ["Vad gjorde vi igår?", "Berätta om Ellie", "Kan du hitta på en saga om en drake?",
          "Vad ska vi äta ikväll?", "Hur gammal är Tula nu?", "Vad tycker du om jobbet på Crewlo?", "Hej!", "Tack!"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tw = Twin("robin", save=False)
    tw.memory.embed_one("uppvärmning")
    for label, warm in (("utan förhämtning", False), ("med förhämtning (inbäddningen klar under talet)", True)):
        rows: dict = {}
        for q in FRAGOR * 3:
            EMBED_CACHE.d.clear()
            if warm:
                tw.prefetch(q)
            u = hamtning.prepare(tw, q)
            for k, v in u.ms.items():
                rows.setdefault(k, []).append(v)
            rows.setdefault("grind:" + u.gate, []).append(1)
        print(f"\n== {label}")
        for k, v in rows.items():
            if k.startswith("grind:"):
                print(f"  {k:16} {len(v)} frågor")
            else:
                print(f"  {k:16} median {statistics.median(v):6.1f} ms   max {max(v):6.1f} ms")


if __name__ == "__main__":
    main()
