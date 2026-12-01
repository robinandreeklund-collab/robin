"""Entiteter: personer, djur, platser, organisationer och saker som minnet handlar om, med smeknamn och hörfel.

- Varje faktum kopplas till de entiteter det handlar om (minne_entitet). Nämns en entitet i det som sägs lyfts
  minnen om den i hämtningen (Mem0 2026: entitetsmatchning som tredje signal bredvid betydelse och ord).
- alias: andra namn för samma sak ("Robban" = Robin). horfel: hur taligenkänningen hör fel ("Cruel" = Crewlo); de
  rättas i texten innan hjärnan läser den. Sömnen (somn.py) slår ihop dubbletter ("Elle" och "Ellie").
- Att hitta entiteter i en mening är ett förkompilerat reguljärt uttryck: under en millisekund, inget modellanrop.
"""
import json
import re
import threading

from . import db

TYPER = ["person", "djur", "plats", "organisation", "sak", "handelse"]
# Kända från början (finns även i personan). Sömnen och skrivvägen lägger till resten.
SEED = [("Robin", "person", "Robin själv, ägaren", ["Robban"], []),
        ("Crewlo", "organisation", "Robins företag och plattform", [], ["Cruel", "Crew lo", "Kruelo", "Crewlow"])]

_lock = threading.Lock()
_cache: dict = {"key": None, "rx": None, "by_name": {}}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def seed(con, extra_names: list[tuple[str, str]] | None = None):
    for namn, typ, besk, alias, horfel in SEED:
        _upsert(con, namn, typ, besk, alias, horfel)
    for namn, typ in extra_names or []:
        _upsert(con, namn, typ, "", [], [])
    con.commit()


def _upsert(con, namn, typ, besk="", alias=(), horfel=()) -> int:
    r = con.execute("SELECT id, alias, horfel, beskrivning FROM entiteter WHERE lower(namn) = lower(?)", (namn,)).fetchone()
    if r:
        a = sorted(set(json.loads(r["alias"])) | set(alias))
        h = sorted(set(json.loads(r["horfel"])) | set(horfel))
        con.execute("UPDATE entiteter SET alias = ?, horfel = ?, beskrivning = ?, uppdaterad = ? WHERE id = ?",
                    (json.dumps(a, ensure_ascii=False), json.dumps(h, ensure_ascii=False), r["beskrivning"] or besk,
                     db.now(), r["id"]))
        return r["id"]
    cur = con.execute("INSERT INTO entiteter (namn, typ, beskrivning, alias, horfel, skapad, uppdaterad) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (namn, typ if typ in TYPER else "sak", besk, json.dumps(list(alias), ensure_ascii=False),
                       json.dumps(list(horfel), ensure_ascii=False), db.now(), db.now()))
    return cur.lastrowid


def resolve(con, namn: str, typ: str = "sak") -> int | None:
    """Id för en entitet med det här namnet eller smeknamnet; skapas om den inte finns."""
    namn = re.sub(r"\s+", " ", (namn or "").strip(" .,!?\"'"))
    if len(namn) < 2 or len(namn) > 60:
        return None
    by = _index(con)["by_name"]
    if _norm(namn) in by:
        return by[_norm(namn)]
    i = _upsert(con, namn[0].upper() + namn[1:], typ)
    _cache["key"] = None
    return i


def _index(con) -> dict:
    """Förkompilerat sökmönster över alla namn, smeknamn och hörfel (byggs om när entiteterna ändras)."""
    key = con.execute("SELECT COUNT(*), MAX(uppdaterad) FROM entiteter").fetchone()
    key = (key[0], key[1])
    with _lock:
        if _cache["key"] == key:
            return _cache
        by_name, fel = {}, {}
        for r in con.execute("SELECT id, namn, alias, horfel FROM entiteter"):
            for n in [r["namn"], *json.loads(r["alias"])]:
                by_name[_norm(n)] = r["id"]
            for h in json.loads(r["horfel"]):
                by_name[_norm(h)] = r["id"]
                fel[_norm(h)] = r["namn"]
        names = sorted(by_name, key=len, reverse=True)
        # valfritt genitiv-s: "Ellies hamster" ska hitta Ellie
        rx = re.compile(r"(?<![\wåäöÅÄÖ])(" + "|".join(re.escape(n) for n in names) + r")s?(?![\wåäöÅÄÖ])",
                        re.IGNORECASE) if names else None
        names_fel = sorted(fel, key=len, reverse=True)
        rx_fel = re.compile(r"(?<![\wåäöÅÄÖ])(" + "|".join(re.escape(n) for n in names_fel) + r")(?![\wåäöÅÄÖ])",
                            re.IGNORECASE) if names_fel else None
        _cache.update(key=key, rx=rx, by_name=by_name, rx_fel=rx_fel, fel=fel)
        return _cache


def mentions(con, text: str) -> list[int]:
    """Entiteter som nämns i texten (namn, smeknamn eller hörfel), i ordning, utan dubbletter."""
    ix = _index(con)
    if not ix["rx"] or not text:
        return []
    out = []
    for m in ix["rx"].finditer(text):
        i = ix["by_name"].get(_norm(m.group(1)))
        if i and i not in out:
            out.append(i)
    return out


def correct(con, text: str) -> str:
    """Rättar kända hörfel i det taligenkänningen hörde ("Cruel" -> "Crewlo")."""
    ix = _index(con)
    if not ix.get("rx_fel") or not text:
        return text
    return ix["rx_fel"].sub(lambda m: ix["fel"].get(_norm(m.group(1)), m.group(1)), text)


def link(con, minne_id: int, ids: list[int]):
    for e in set(i for i in ids if i):
        con.execute("INSERT OR IGNORE INTO minne_entitet (minne_id, entitet_id) VALUES (?, ?)", (minne_id, e))


def of_memories(con, ids: list[int]) -> dict[int, set[int]]:
    if not ids:
        return {}
    out: dict[int, set[int]] = {}
    q = ",".join("?" * len(ids))
    for r in con.execute(f"SELECT minne_id, entitet_id FROM minne_entitet WHERE minne_id IN ({q})", ids):
        out.setdefault(r[0], set()).add(r[1])
    return out


def names(con, ids: list[int]) -> list[str]:
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    by = {r[0]: r[1] for r in con.execute(f"SELECT id, namn FROM entiteter WHERE id IN ({q})", ids)}
    return [by[i] for i in ids if i in by]


def add_alias(con, entitet_id: int, alias: str = "", horfel: str = ""):
    r = con.execute("SELECT namn, typ FROM entiteter WHERE id = ?", (entitet_id,)).fetchone()
    if r:
        _upsert(con, r["namn"], r["typ"], "", [alias] if alias else [], [horfel] if horfel else [])
        _cache["key"] = None


def merge(con, keep: int, drop: int):
    """Slår ihop två entiteter (sömnen: "Elle" och "Ellie"). drop:s namn blir ett smeknamn för keep."""
    if keep == drop:
        return
    d = con.execute("SELECT namn, alias, horfel FROM entiteter WHERE id = ?", (drop,)).fetchone()
    k = con.execute("SELECT namn, typ FROM entiteter WHERE id = ?", (keep,)).fetchone()
    if not d or not k:
        return
    _upsert(con, k["namn"], k["typ"], "", [d["namn"], *json.loads(d["alias"])], json.loads(d["horfel"]))
    con.execute("INSERT OR IGNORE INTO minne_entitet (minne_id, entitet_id) "
                "SELECT minne_id, ? FROM minne_entitet WHERE entitet_id = ?", (keep, drop))
    con.execute("DELETE FROM minne_entitet WHERE entitet_id = ?", (drop,))
    con.execute("DELETE FROM entiteter WHERE id = ?", (drop,))
    _cache["key"] = None


def lista(con) -> list[dict]:
    out = []
    for r in con.execute("SELECT e.*, (SELECT COUNT(*) FROM minne_entitet m WHERE m.entitet_id = e.id) AS antal "
                         "FROM entiteter e ORDER BY antal DESC, namn"):
        d = dict(r)
        d["alias"], d["horfel"] = json.loads(d["alias"]), json.loads(d["horfel"])
        out.append(d)
    return out
