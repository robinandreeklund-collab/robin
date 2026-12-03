"""Samtalet hittills: löpande sammanfattning av det pågående samtalet.

Modellen får de HISTORY_TURNS senaste replikerna ordagrant (en förfrågan är redan ~8 500 av 12 288 token). Längre
samtal tappade allt äldre: replik 13 föll bort helt tills episoden skrevs efter samtalet. Nu pressas de repliker som
faller ur fönstret (bara i samma samtal, högst PAUS mellan replikerna) ihop till ett kort stycke som läggs i
bakgrunden, före de ordagranna replikerna.

Uppdateringen görs när det är tyst (appen kör den efter att svaret har spelats upp och ingen annan svarar): när
språkmodellen räknade samtidigt med röst och ansikte blev det osynkat (HANDOVER 12). Hinner den inte används den
förra sammanfattningen; replikerna däremellan är få.
Tvillingens egna påståenden skrivs som 'tvillingen sa', aldrig som fakta (samma lärdom som episoderna).
"""
from datetime import datetime

from . import config, llm
from .episoder import PAUS

SCHEMA = ("CREATE TABLE IF NOT EXISTS samtal_hittills (person TEXT PRIMARY KEY, fran_id INTEGER NOT NULL, "
          "till_id INTEGER NOT NULL, text TEXT NOT NULL, tid TEXT NOT NULL)")
MAX_ORD = 120

SYSTEM = (
    "Du sammanfattar det som hittills sagts i ett pågående samtal mellan {namn} och tvillingen (Robins digitala "
    "tvilling, som svarar som Robin). Sammanfattningen används för att tvillingen ska minnas början av samtalet. "
    "Ta med: vad de pratat om och i vilken ordning, vad {namn} berättat, namn, siffror, datum, beslut, löften och "
    "frågor som inte är besvarade än. Det tvillingen själv påstod skriver du som 'tvillingen sa ...', aldrig som fakta. "
    "Lägg inte till något som inte sades. Skriv på svenska i korta punkter, högst {max} ord totalt. Finns en tidigare "
    "sammanfattning: väv in de nya replikerna i den, så att allt viktigt från början finns kvar."
)


def _schema(con):
    con.execute(SCHEMA)


def _lage(con, person: str):
    """-> (fönstrets första id, samtalets första id) eller None. Fönstret = de HISTORY_TURNS senaste replikerna."""
    ids = [r[0] for r in con.execute("SELECT id FROM samtal WHERE person = ? ORDER BY id DESC LIMIT ?",
                                     (person, config.HISTORY_TURNS)).fetchall()]
    if len(ids) < config.HISTORY_TURNS:
        return None
    start = min(ids)
    forst, senast = start, None
    for r in con.execute("SELECT id, tid FROM samtal WHERE person = ? AND id <= ? ORDER BY id DESC LIMIT 400",
                         (person, start)).fetchall():
        t = datetime.fromisoformat(r["tid"])
        if senast and (senast - t).total_seconds() > PAUS:
            break
        forst, senast = r["id"], t
    return start, forst


def hamta(con, person: str) -> str:
    """Sammanfattningen av det som fallit ur fönstret i det pågående samtalet, eller ''."""
    _schema(con)
    lage = _lage(con, person)
    if not lage or lage[1] >= lage[0]:
        return ""
    start, forst = lage
    r = con.execute("SELECT fran_id, till_id, text FROM samtal_hittills WHERE person = ?", (person,)).fetchone()
    if r and r["fran_id"] == forst and r["till_id"] < start:
        return r["text"]
    return ""


def behover(con, person: str) -> bool:
    _schema(con)
    lage = _lage(con, person)
    if not lage or lage[1] >= lage[0]:
        return False
    start, forst = lage
    r = con.execute("SELECT fran_id, till_id FROM samtal_hittills WHERE person = ?", (person,)).fetchone()
    bas = r["till_id"] if r and r["fran_id"] == forst else forst - 1
    return bas < start - 1 and con.execute("SELECT 1 FROM samtal WHERE person = ? AND id > ? AND id < ? LIMIT 1",
                                           (person, bas, start)).fetchone() is not None


def uppdatera(con, client, person: str, namn: str | None = None) -> bool:
    """Väver in replikerna som fallit ur fönstret sedan förra gången. -> True om sammanfattningen skrevs om."""
    if not behover(con, person):
        return False
    start, forst = _lage(con, person)
    r = con.execute("SELECT fran_id, till_id, text FROM samtal_hittills WHERE person = ?", (person,)).fetchone()
    samma = r and r["fran_id"] == forst
    bas, forra = (r["till_id"], r["text"]) if samma else (forst - 1, "")
    rader = con.execute("SELECT id, roll, text FROM samtal WHERE person = ? AND id > ? AND id < ? ORDER BY id",
                        (person, bas, start)).fetchall()
    namn = namn or person.capitalize()
    rep = "\n".join(f"{namn if x['roll'] == 'user' else 'Tvillingen'}: {x['text']}" for x in rader
                    if not x["text"].startswith("["))
    if not rep.strip():
        return False
    user = (f"Tidigare sammanfattning:\n{forra}\n\n" if forra else "") + f"Nya repliker:\n{rep}"
    text = llm.chat(client, SYSTEM.format(namn=namn, max=MAX_ORD), user, temperature=0.2, max_tokens=400)
    if not text:
        return False
    con.execute("INSERT OR REPLACE INTO samtal_hittills VALUES (?, ?, ?, ?, ?)",
                (person, forst, rader[-1]["id"], text.strip(), datetime.now().isoformat(timespec="seconds")))
    con.commit()
    return True


def prompt_rad(con, person: str) -> str:
    s = hamta(con, person)
    return (f"Tidigare i det här samtalet (sammanfattat; replikerna efter detta finns ordagrant ovanför):\n{s}\n"
            if s else "")
