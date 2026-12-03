"""Följdfrågor: hittar sökningen rätt minne när frågan bara säger 'han', 'hon', 'där' eller 'då' och personen eller
saken står i förra repliken? Facit i brain/data/minnessok/foljd.json (gitignorerad). Mäter recall@1/5/8 med
produktionens sökning (bge-m3 + reranker) för olika sätt att bygga sökfrågan. Ingen databas ändras.
  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\foljd.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from openai import OpenAI
from robin_brain import config, db, entiteter, hamtning
from robin_brain.memory import Memory

con = db.connect()
mem = Memory(con, OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio"))
fragor = json.loads((config.DATA / "minnessok" / "foljd.json").read_text(encoding="utf-8"))
# kontroll: samma frågor utan att de är följdfrågor (förra repliken tom) ska inte bli sämre med metoden
_alla = json.loads((config.DATA / "minnessok" / "testset.json").read_text(encoding="utf-8"))[::4]
# ämnesbyte: förra repliken är en annan, orelaterad fråga
FRISTAENDE = [{**f, "forra": _alla[i - 1]["fraga"]} for i, f in enumerate(_alla)]


def sok(q_text, vec_text, vem="robin"):
    v = mem.embed_one(vec_text)
    return [m["id"] for m in mem.search(q_text, vem, vem == "robin", k=8, min_score=0.0, vec=v, track=False)]


METODER = {
    "bara frågan": lambda f: (f["fraga"], f["fraga"]),
    "förra + frågan": lambda f: ((f.get("forra", "") + " " + f["fraga"]).strip(),) * 2,
    "produktion (hamtning.sokfraga)": lambda f: (hamtning.sokfraga(f["fraga"], f.get("forra", ""),
                                                                       entiteter.mentions(con, f["fraga"])),) * 2,
}

for namn, bygg in METODER.items():
    for setnamn, fs in (("följdfrågor", fragor), ("fristående", FRISTAENDE)):
        r = {1: [], 5: [], 8: []}
        for f in fs:
            q, vt = bygg(f)
            ids = sok(q, vt, f.get("vem", "robin"))
            for k in r:
                r[k].append(any(i in f["facit"] for i in ids[:k]))
        print(f"{namn:34s} {setnamn:12s} n={len(fs):3d}  " + "  ".join(f"R@{k} {np.mean(v):.3f}" for k, v in r.items()),
              flush=True)
