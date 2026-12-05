"""Människoprovet (research/som-en-riktig-manniska-2026-12-05.md, §4): hur nära ett mänskligt samtal tvillingen är,
räknat ur rt-loggen och samtalshistoriken för de senaste svaren (efter en generalrepetition eller ett möte).

  turgap      tystnad tills turen räknas som slut + tid till första ljud och bild (mål: median under 0,4 s till ljud)
  reaktioner  andel svar som fick en omedelbar reaktion ("Hmm.", "Yeah,")
  skratt      svar som började med ett skratt
  assistentton  meningar som låter som en chattbot (borde vara 0: de stryks innan de hörs)
  avbrott     svar som klipptes för att någon avbröt
  glapp       uppehåll i ljudet (samma regel som analys_lagg)

  brain\\.venv\\Scripts\\python.exe twin\\app\\manniskoprov.py [antal=7] [--vem publik]"""
import json
import re
import sqlite3
import statistics as st
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "brain"))
from robin_brain.twin import AI_TON  # noqa: E402

N = int(next((a for a in sys.argv[1:] if a.isdigit()), "7"))
VEM = sys.argv[sys.argv.index("--vem") + 1] if "--vem" in sys.argv else "publik"
rader = [json.loads(x) for x in (REPO / "brain" / "data" / "rt_logg.jsonl").read_text(encoding="utf-8").splitlines()
         if '"paket"' in x][-N:]


def glapp(p, buffert=0.3):
    start, spelat, n = p[0]["ut"] + buffert, 0.0, 0
    for k in p:
        if k["ut"] > start + spelat + 0.02:
            n += 1
            start += k["ut"] - (start + spelat)
        spelat += k["ljud_s"]
    return n


tystnad = [r["turslut"]["tystnad_ms"] / 1000 for r in rader if r.get("turslut") and r["turslut"].get("tystnad_ms")]
ljud = [r["marks"].get("first_audio") for r in rader if r["marks"].get("first_audio") is not None]
bild = [r["marks"].get("first_av") for r in rader if r["marks"].get("first_av") is not None]
gap_ljud = [(r["turslut"]["tystnad_ms"] / 1000) + r["marks"]["first_audio"] for r in rader
            if r.get("turslut") and r["turslut"].get("tystnad_ms") and r["marks"].get("first_audio") is not None]
gap_bild = [(r["turslut"]["tystnad_ms"] / 1000) + r["marks"]["first_av"] for r in rader
            if r.get("turslut") and r["turslut"].get("tystnad_ms") and r["marks"].get("first_av") is not None]
med = lambda x: f"{st.median(x):.2f} s" if x else "-"
print(f"Människoprovet, de senaste {len(rader)} svaren")
print(f"  turslut (tystnad)      median {med(tystnad)}   {[round(x, 2) for x in tystnad]}")
print(f"  första ljud efter tur   median {med(ljud)}")
print(f"  första bild efter tur   median {med(bild)}")
print(f"  TURGAP till ljud        median {med(gap_ljud)}   (människor: ~0,2 s)")
print(f"  TURGAP till bild        median {med(gap_bild)}")
print(f"  reaktioner              {sum(1 for r in rader if r.get('kvitto'))} av {len(rader)}")
print(f"  glapp i ljudet          {sum(glapp(r['paket']) for r in rader if r.get('paket'))}")
con = sqlite3.connect(REPO / "brain" / "data" / "tvilling.db")
svar = [t for (t,) in con.execute("SELECT text FROM samtal WHERE person = ? AND roll = 'assistant' ORDER BY id DESC LIMIT ?",
                                  (VEM, len(rader)))]
meningar = [m for t in svar for m in re.split(r"(?<=[.!?])\s+", t)]
print(f"  skratt                  {sum(1 for t in svar if re.match(r'\s*(ha){2,}', t, re.I))} av {len(svar)}")
print(f"  assistentton (sparat)   {sum(1 for m in meningar if AI_TON.search(m))} meningar   (stryks före rösten)")
print(f"  avbrott                 {sum(1 for t in svar if '[blev avbruten' in t)}")
