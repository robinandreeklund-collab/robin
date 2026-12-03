r"""Påminnelsens datum räknas i kod när dagen står i det användaren sa (modellen räknade fel på veckodagar).
  brain\.venv\Scripts\python.exe brain\test_paminnelse_tid.py"""
import json, sqlite3, sys, types
from datetime import datetime, timedelta
sys.path.insert(0, __import__("os").path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8")
from robin_brain import tid
from robin_brain.tools import ToolRunner

nu = datetime(2026, 12, 3, 8, 45)  # torsdag
fall = [("Påminn mig på lördag klockan tio att köpa jacka", (2026, 12, 5, 10, 0)),
        ("Elton har tandläkartid på tisdag klockan 14.20, påminn mig", (2026, 12, 8, 14, 20)),
        ("påminn mig imorgon klockan åtta", (2026, 12, 4, 8, 0)),
        ("nästa vecka fredag kl 9", (2026, 12, 11, 9, 0)),
        ("halv nio på söndag", (2026, 12, 6, 8, 30)),
        ("den 2 januari kl 10", (2027, 1, 2, 10, 0)),
        ("om en timme", (2026, 12, 3, 9, 45))]
fel = 0
for text, mal in fall:
    d, kl, exakt = tid.tolka_tid(text, nu)
    x = exakt or datetime(d.year, d.month, d.day, *(kl or (9, 0)))
    ok = x == datetime(*mal)
    fel += not ok
    print("OK " if ok else "FEL", text, "->", x)
# verktyget: modellen skickar fel dag (idag), användaren sa tisdag -> tisdag vinner
con = sqlite3.connect(":memory:"); con.row_factory = sqlite3.Row
con.execute("CREATE TABLE paminnelser (id INTEGER PRIMARY KEY, text TEXT, nar TEXT, for_vem TEXT, skapad_av TEXT, klar INTEGER DEFAULT 0)")
r = ToolRunner(con, None, "robin", True)
idag = datetime.now().date()
r.twin = types.SimpleNamespace(_senaste_fraga="Påminn mig på tisdag klockan 14.20 om tandläkaren")
res = r.skapa_paminnelse("tandläkaren", f"{idag}T14:20")
nar = datetime.fromisoformat(res["skapad"]["nar"])
ok = nar.weekday() == 1 and nar.date() > idag and (nar.hour, nar.minute) == (14, 20)
fel += not ok
print("OK " if ok else "FEL", "verktyget rättar idag -> tisdag:", res["skapad"])
print("klart," , "alla rätt" if not fel else f"{fel} fel")
sys.exit(1 if fel else 0)
