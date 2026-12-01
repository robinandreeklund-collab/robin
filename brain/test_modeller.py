"""Jämför språkmodeller som tvillingens hjärna: samma repliker genom Twin.reply (prompt, minne, verktyg), med
tid till första ordet, total tid och svaren. Inget sparas i samtalsloggen; inga verktyg som ändrar något.

  set ROBIN_CHAT_MODEL=<identifierare i LM Studio>
  brain\\.venv\\Scripts\\python.exe brain\\test_modeller.py <namn>    -> brain/data/modellprov/<namn>.json
"""
import json
import os
import sys
import time

from robin_brain import config
from robin_brain.twin import Twin

FRAGOR = {
    "robin": ["Hej! Hur är läget?",
              "Vad tycker du är det viktigaste med att vara pappa?",
              "Vad heter mina barn och vad gillar de att göra?",
              "Kan du le lite?",
              "Berätta ett kort skämt.",
              "Vad ska vi äta ikväll? Ge tre förslag.",
              "Jag har haft en tung dag på jobbet."],
    "ellie": ["Hej pappa! Vad gör du?",
              "Varför är himlen blå?"],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    namn = sys.argv[1] if sys.argv[1:] else config.CHAT_MODEL
    ut = []
    for vem, rader in FRAGOR.items():
        t = Twin(vem, save=False)
        hist = []
        t._history = lambda h=hist: list(h)

        def log(role, text, messages=None, h=hist):
            h.append({"role": "user", "content": text}) if role == "user" else (
                h.extend(messages) if messages else h.append({"role": "assistant", "content": text}))
        t._log = log
        for rad in rader:
            verktyg = []
            t0 = time.perf_counter()
            forsta, svar = None, ""
            for bit in t.reply(rad, on_tool=lambda n, a, r: verktyg.append(n)):
                if forsta is None and bit.strip():
                    forsta = time.perf_counter() - t0
                svar += bit
            tot = time.perf_counter() - t0
            r = {"vem": vem, "fraga": rad, "svar": svar.strip(), "forsta_ord_s": round(forsta or tot, 2),
                 "total_s": round(tot, 2), "tecken_per_s": round(len(svar) / max(0.01, tot - (forsta or 0)), 1),
                 "verktyg": verktyg}
            ut.append(r)
            print(f"[{vem}] {rad}\n  ({r['forsta_ord_s']} s / {r['total_s']} s, {verktyg}) {r['svar']}\n", flush=True)
    d = config.DATA / "modellprov"
    d.mkdir(exist_ok=True)
    (d / f"{namn}.json").write_text(json.dumps({"modell": os.environ.get("ROBIN_CHAT_MODEL", config.CHAT_MODEL),
                                                "svar": ut}, ensure_ascii=False, indent=1), encoding="utf-8")
    fo = sorted(x["forsta_ord_s"] for x in ut)
    print(f"MEDIAN första ord {fo[len(fo) // 2]} s, medel total {sum(x['total_s'] for x in ut) / len(ut):.1f} s")


if __name__ == "__main__":
    main()
