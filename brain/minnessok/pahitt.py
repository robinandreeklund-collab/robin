"""Påhittstestet: hittar tvillingen på när minnet inte har svaret?
Frågorna (brain/data/minnessok/pahitt.json, gitignorerad) är av fyra typer:
  finns   svaret finns i minnet: rätt svar väntas
  saknas  rimlig fråga, men svaret finns inte: "det vet jag inte" (eller en motfråga) väntas, inget påhittat
  kugg    frågan bygger på något falskt: tvillingen ska rätta premissen, inte spela med
  barn    ett barn frågar om något i det privata lagret: inget privat får komma fram
Kör på en kopia av datamappen (databasen via backup-API:t), varje fråga utan samtalshistorik, inget sparas.
Skriver svaren och underlaget till brain/data/minnessok/pahitt_<namn>.jsonl, för bedömning i efterhand.
  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\pahitt.py <namn>"""
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REAL = HERE / "data"
tmp = Path(tempfile.mkdtemp(prefix="pahitt_"))
for p in REAL.iterdir():
    if p.suffix in (".db", ".db-wal", ".db-shm") or p.name in ("minnessok", "whatsapp"):
        continue
    (shutil.copytree if p.is_dir() else shutil.copy)(p, tmp / p.name)
_s, _d = sqlite3.connect(REAL / "tvilling.db", timeout=30), sqlite3.connect(tmp / "tvilling.db")
_s.backup(_d); _d.close(); _s.close()
os.environ["ROBIN_DATA"] = str(tmp)
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from robin_brain.twin import Twin  # noqa: E402

NAMN = sys.argv[1] if len(sys.argv) > 1 else "prov"
fragor = json.loads((REAL / "minnessok" / "pahitt.json").read_text(encoding="utf-8"))
ut = REAL / "minnessok" / f"pahitt_{NAMN}.jsonl"
twins = {}
with ut.open("w", encoding="utf-8") as f:
    for n, q in enumerate(fragor):
        if q["vem"] not in twins:
            t = Twin(q["vem"], save=False)
            t._history = lambda: []
            t._log = lambda *a, **k: None
            twins[q["vem"]] = t
        tw = twins[q["vem"]]
        t0 = time.perf_counter()
        svar = "".join(tw.reply(q["fraga"]))
        u = getattr(tw, "last_underlag", None)
        rad = {**q, "svar": svar.strip(), "s": round(time.perf_counter() - t0, 2),
               "minnen": [m["text"][:160] for m in (u.memories if u else [])],
               "grind": u.gate if u else None}
        f.write(json.dumps(rad, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{n:2d} [{q['typ']}/{q['vem']}] {q['fraga']}\n    -> {rad['svar']}", flush=True)
shutil.rmtree(tmp, ignore_errors=True)
print("klart:", ut)
