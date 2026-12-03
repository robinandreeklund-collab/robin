"""Prov av minnesändring i samtal (verktyget andra_minne + bekräftelse i koden), på en KOPIA av databasen.

Fall: Robin rättar ett minne och säger ja; Robin ber om en ändring och säger nej; ett barn försöker ändra ett
minne om någon annan. Kontrollerar att inget ändras före ett ja, och att det gamla minnet stängs (inte raderas).

  brain\\.venv\\Scripts\\python.exe brain\\test_minnesandring.py
"""
import os
import re
import shutil
import sys
import sqlite3
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp(prefix="minnesprov_"))
for f in (HERE / "data").glob("*.db"):
    _s, _d = sqlite3.connect(f, timeout=30), sqlite3.connect(tmp / f.name)  # backup-API: tar med WAL-innehållet
    _s.backup(_d); _d.close(); _s.close()
os.environ["ROBIN_DATA"] = str(tmp)
sys.path.insert(0, str(HERE))

from robin_brain.twin import Twin  # noqa: E402


def samtal(who, lines, forbered=None):
    twin = Twin(who, save=False)
    hist = []
    twin._history = lambda h=hist: list(h)

    def log(role, text, messages=None, h=hist):
        if role == "user":
            h.append({"role": "user", "content": text})
        else:
            h.extend(messages) if messages else h.append({"role": "assistant", "content": text})
    twin._log = log
    if forbered:
        forbered(twin)
    print(f"\n===== {who} =====")
    for line in lines:
        tools = []
        ans = "".join(twin.reply(line, on_tool=lambda n, a, r: tools.append(f"{n} -> {r}")))
        print(f"> {line}\n  {ans.strip()}")
        for t in tools:
            print(f"    [{t[:200]}]")
        print(f"    väntande: {twin.tools.vantande and twin.tools.vantande['gammalt']!r}")
    return twin


def finns(twin, text):
    r = twin.con.execute("SELECT id, giltig_till FROM minnen WHERE text = ?", (text,)).fetchall()
    return [(x["id"], x["giltig_till"]) for x in r]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    gammalt = "Elton spelar fotboll varje tisdag."
    fel = 0

    def lagg(twin):
        twin.memory.add(gammalt, "familj", "robin")
    t = samtal("robin", ["Du minns fel, Elton spelar inte fotboll längre. Han spelar innebandy på tisdagar nu.",
                         "Ja, gör det."], lagg)
    # minnet har flera fotbollsminnen om Elton (lördagsträningen, matcherna i Ulvåker, testets eget): något av dem
    # ska vara stängt och ersatt
    old = [(r["id"], r["text"]) for r in t.con.execute(
        "SELECT id, text FROM minnen WHERE text LIKE '%Elton%fotboll%' AND giltig_till IS NOT NULL")]
    nya = t.con.execute("SELECT text FROM minnen WHERE text LIKE '%innebandy%' AND giltig_till IS NULL").fetchall()
    print("stängda:", old, "nya:", [r["text"] for r in nya])
    if not old or not nya or any(re.match(r"Robin (minns|vet|säger)", r["text"]) for r in nya):
        print("FEL: ändringen genomfördes inte rätt")
        fel += 1

    gammalt2 = "Robin dricker kaffe varje morgon."

    def lagg2(twin):
        twin.memory.add(gammalt2, "person", "robin")
    t = samtal("robin", ["Ändra det där om kaffet, jag dricker te på morgonen nu.", "Nej, vänta, låt det vara."], lagg2)
    if finns(t, gammalt2)[0][1] is not None:
        print("FEL: ändrades trots nej")
        fel += 1

    gammalt3 = "Robin gillar att springa på kvällarna."

    def lagg3(twin):
        twin.memory.add(gammalt3, "familj", "robin")
    t = samtal("ellie", ["Pappa springer inte, ändra det. Han cyklar.", "Ja!"], lagg3)
    if finns(t, gammalt3)[0][1] is not None:
        print("FEL: barnet kunde ändra ett minne om Robin")
        fel += 1
    print(f"\nTOTALT: {3 - fel}/3 rätt")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
