"""Prov av träning i samtalet (verktyget starta_ovning + svaren i koden), på en KOPIA av databasen.

  brain\\.venv\\Scripts\\python.exe brain\\test_ovning.py
"""
import os
import shutil
import sys
import sqlite3
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp(prefix="ovningsprov_"))
for f in (HERE / "data").glob("*.db"):
    _s, _d = sqlite3.connect(f, timeout=30), sqlite3.connect(tmp / f.name)  # backup-API: tar med WAL-innehållet
    _s.backup(_d); _d.close(); _s.close()
os.environ["ROBIN_DATA"] = str(tmp)
sys.path.insert(0, str(HERE))

from robin_brain.twin import Twin  # noqa: E402

REPLIKER = [
    "Ska vi träna lite? Vad kan vi göra?",
    "Kör en rätta mig-övning om föräldraskap.",
    "Nej, jag skulle mer säga: kom igen nu, skärmen av, så hittar vi på något roligt istället.",
    "Ja, en till!",
    "A",
    "Kan du intervjua mig lite om uppväxten?",
    "Vi bodde i ett gult trähus i Gate, och jag cyklade till skolan varje dag.",
    "Nej, det räcker för idag.",
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    twin = Twin("robin", save=False)
    hist = []
    twin._history = lambda h=hist: list(h)

    def log(role, text, messages=None, h=hist):
        if role == "user":
            h.append({"role": "user", "content": text})
        else:
            h.extend(messages) if messages else h.append({"role": "assistant", "content": text})
    twin._log = log
    fore = twin.con.execute("SELECT COUNT(*) FROM traning WHERE besvarad IS NOT NULL").fetchone()[0]
    for line in REPLIKER:
        tools = []
        ans = "".join(twin.reply(line, on_tool=lambda n, a, r: tools.append(f"{n} {a}")))
        print(f"> {line}\n  {ans.strip()}")
        for t in tools:
            print(f"    [{t[:160]}]")
    efter = twin.con.execute("SELECT COUNT(*) FROM traning WHERE besvarad IS NOT NULL").fetchone()[0]
    print(f"\nbesvarade övningar: {fore} -> {efter} (väntat +2: den andra rätta-övningen avbryts av intervjun)")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
