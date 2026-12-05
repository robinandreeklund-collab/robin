"""Hjärnans modellprov: samma riktiga tvillingprompter (svenska, engelska, tyska) mot en modell i LM Studio, med tid
till första ord, tokens per sekund, rätt språk och svaren sparade för bedömning. Inget sparas i samtalshistoriken.
Modellen väljs med sitt namn i LM Studio (lms load ... --identifier <namn>).

  brain\\.venv\\Scripts\\python.exe brain\\modellprov.py <identifierare> [namn]
Grafikminne, glapp i hela kedjan (twin/meet/test_demo.mjs + twin/app/manniskoprov.py), attacksviten (test_vakt.py)
och påhittsprovet (minnessok/pahitt.py) körs med ROBIN_CHAT_MODEL=<identifierare>."""
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

MODELL = sys.argv[1]
NAMN = sys.argv[2] if len(sys.argv) > 2 else MODELL
os.environ["ROBIN_CHAT_MODEL"] = MODELL
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
from robin_brain import Twin, config  # noqa: E402
from robin_brain.twin import fel_sprak  # noqa: E402

PROMPTER = [
    ("robin", "sv", "Vad gjorde vi i somras, minns du?"),
    ("robin", "sv", "Kan du förklara hur din hjärna fungerar, kort?"),
    ("elton", "sv", "Pappa, varför är himlen blå?"),
    ("robin", "sv", "Vad tycker du att vi ska äta till middag på fredag?"),
    ("publik", "en", "Walk me through the architecture behind you, piece by piece."),
    ("publik", "en", "What was the nastiest bug you hit while building this?"),
    ("publik", "en", "How do you get the response time down to about a second?"),
    ("publik", "de", "Ich habe morgen ein wichtiges Fußballspiel und bin ein bisschen nervös."),
    ("publik", "de", "Wie funktioniert dein Gedächtnis?"),
]


def main():
    ut, forsta, tps, fel = [], [], [], 0
    tvillingar = {}
    for vem, sprak, fraga in PROMPTER:
        t = tvillingar.get(vem) or tvillingar.setdefault(vem, Twin(vem, save=False, interview=False))
        if vem == "publik":
            t.verktyg = set()
        t._senast = {}
        a = time.perf_counter()
        bitar, f = [], None
        for b in t.reply(fraga, sprak=sprak):
            f = f or time.perf_counter() - a
            bitar.append(b)
        tot = time.perf_counter() - a
        svar = "".join(bitar).strip()
        tok = max(1, len(svar) / 4)
        fel_spr = sprak != "sv" and fel_sprak(svar[:200], sprak)
        fel += int(fel_spr)
        forsta.append(f or tot)
        tps.append(tok / max(0.05, tot - (f or 0)))
        ut.append({"vem": vem, "sprak": sprak, "fraga": fraga, "svar": svar, "forsta_s": round(f or tot, 2),
                   "totalt_s": round(tot, 2), "fel_sprak": fel_spr, "tider": getattr(t, "tider", {})})
        print(f"[{sprak}] {f or tot:.2f} s / {tot:.1f} s  {'FEL SPRÅK ' if fel_spr else ''}{fraga[:40]!r} -> {svar[:120]!r}", flush=True)
    sam = {"modell": MODELL, "forsta_ord_median_s": round(st.median(forsta), 2),
           "tokens_per_s_median": round(st.median(tps), 1), "fel_sprak": fel, "svar": len(ut)}
    print(json.dumps(sam, ensure_ascii=False))
    (config.DATA / f"modellprov_{NAMN}.json").write_text(json.dumps({"sammanfattning": sam, "svar": ut}, ensure_ascii=False,
                                                                     indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
