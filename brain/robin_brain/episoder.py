"""Episodminne: vad tvillingen och familjen har pratat om, samtal för samtal.

Faktaminnet (memory.py) säger vem Robin är. Det här minns händelser: "igår kväll pratade jag med Ellie om att åka
till köpcentrum, jag lovade att vi kunde åka på lördag". Efter varje samtal (tystnad en stund) skriver språkmodellen
en kort sammanfattning: vad ni pratade om, vad som bestämdes eller lovades, stämningen, och vad som är värt att följa
upp. Relativa tider ("imorgon") skrivs om till riktiga datum. Gäller alla som pratar med tvillingen, även barnen.

Inför varje replik får tvillingen det senaste samtalet med personen (om det inte är det pågående) och äldre samtal
som passar det som sägs nu (vektorsökning med bge-m3), med relativ tid ("i förrgår").
"""
import json
from datetime import datetime, timedelta

import numpy as np

from . import db, llm, tid

SCHEMA = """
CREATE TABLE IF NOT EXISTS episoder (
    id INTEGER PRIMARY KEY,
    person TEXT NOT NULL,          -- vem tvillingen pratade med
    start TEXT NOT NULL,
    slut TEXT NOT NULL,
    fran_id INTEGER NOT NULL,      -- samtal.id, första och sista repliken
    till_id INTEGER NOT NULL,
    sammanfattning TEXT NOT NULL,
    folj_upp TEXT NOT NULL DEFAULT '',   -- löften, planer, frågor att ta upp nästa gång
    amnen TEXT NOT NULL DEFAULT '',
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS episoder_person ON episoder (person, slut);
"""

PAUS = 20 * 60   # mer än så här mellan två repliker = nytt samtal

SYSTEM = (
    "Du skriver tvillingens dagbok. Tvillingen är Robins digitala tvilling (\"jag\"). Läs samtalet och skriv vad som "
    "hände, kort, i jag-form från tvillingens håll, som man minns ett samtal: vem jag pratade med, vad vi pratade om, "
    "vad som bestämdes, lovades eller planerades, och hur stämningen var. Skriv om relativa tider till riktiga datum "
    "('imorgon' -> 'tisdag 1 december'). Hitta inte på något som inte sades. Hoppa över småprat utan innehåll. "
    "Det jag (tvillingen) själv påstod om fakta skriver du inte som fakta, för det kan ha varit fel: skriv vad "
    "personen frågade om eller berättade ('Robin frågade vilka sporter Elton håller på med'), inte mina svar. "
    "folj_upp: sådant jag bör ta upp eller komma ihåg nästa gång (löften, planer, något som skulle hända, en fråga "
    "som inte blev besvarad), annars tomt. amnen: några korta ämnesord."
)


def ensure(con):
    con.executescript(SCHEMA)
    con.commit()


def _sessions(rows):
    """Delar repliker i samtal där det är mer än PAUS mellan två repliker."""
    out, cur, last = [], [], None
    for r in rows:
        t = datetime.fromisoformat(r["tid"])
        if last and (t - last).total_seconds() > PAUS and cur:
            out.append(cur)
            cur = []
        cur.append(r)
        last = t
    if cur:
        out.append(cur)
    return out


def _namn(person: str) -> str:
    return person.capitalize()


def summarize(client, person: str, rows) -> dict | None:
    lines = [f"{_namn(person) if r['roll'] == 'user' else 'Jag (tvillingen)'}: {r['text']}" for r in rows
             if r["text"] and not r["text"].startswith("[")]
    if sum(1 for r in rows if r["roll"] == "user" and not r["text"].startswith("[")) < 2:
        return None
    start = datetime.fromisoformat(rows[0]["tid"])
    head = (f"Samtalet hölls {tid.datum_text(start.date(), True)}, kl. {start:%H:%M} ({tid.dygn(start.hour)}). "
            f"(Säger någon 'imorgon' i samtalet betyder det {tid.datum_text(start.date() + timedelta(1))}.)\n"
            f"Jag pratade med {_namn(person)} (taligenkänningen kan ha hört fel på enstaka ord, och ibland pratar ett "
            f"barn fast det står {_namn(person)}: lita på vad som sägs).\n\n")
    out = llm.chat_json(client, SYSTEM, head + "\n".join(lines)[-7000:] +
                        '\n\nSvara som {"sammanfattning": "2-4 meningar", "folj_upp": "...", "amnen": "ord, ord"}.',
                        temperature=0.2, max_tokens=500)
    if not isinstance(out, dict):
        return None
    ep = {k: _txt(out.get(k), " " if k != "amnen" else ", ") for k in ("sammanfattning", "folj_upp", "amnen")}
    return ep if ep["sammanfattning"] else None


def _txt(v, sep: str) -> str:
    """Modellen svarar ibland med en lista i stället för text."""
    if isinstance(v, list):
        return sep.join(str(x).strip() for x in v if str(x).strip())
    return str(v or "").strip()


def run(con, client, memory, quiet_s: int = 45) -> list[dict]:
    """Sammanfattar avslutade samtal (tyst i quiet_s sekunder) som inte har en episod än. Alla personer."""
    ensure(con)
    made = []
    now = datetime.now()
    for (person,) in con.execute("SELECT DISTINCT person FROM samtal").fetchall():
        last = con.execute("SELECT MAX(till_id) FROM episoder WHERE person = ?", (person,)).fetchone()[0] or 0
        rows = con.execute("SELECT id, roll, text, tid FROM samtal WHERE person = ? AND id > ? ORDER BY id",
                           (person, last)).fetchall()
        if not rows:
            continue
        for sess in _sessions(rows):
            if (now - datetime.fromisoformat(sess[-1]["tid"])).total_seconds() < quiet_s:
                break  # pågår fortfarande
            ep = summarize(client, person, sess) if person != "publik" else None  # publik: ingen episod, bara markerad
            if ep:
                emb = memory._embed([ep["sammanfattning"] + " " + ep["folj_upp"] + " " + ep["amnen"]])[0]
                con.execute("INSERT INTO episoder (person, start, slut, fran_id, till_id, sammanfattning, folj_upp, "
                            "amnen, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (person, sess[0]["tid"], sess[-1]["tid"], sess[0]["id"], sess[-1]["id"],
                             ep["sammanfattning"], ep["folj_upp"], ep["amnen"], emb.astype(np.float32).tobytes()))
                made.append({"person": person, **ep})
            else:  # för kort: markera som läst med en tom rad så att den inte provas igen
                con.execute("INSERT INTO episoder (person, start, slut, fran_id, till_id, sammanfattning, embedding) "
                            "VALUES (?, ?, ?, ?, ?, '', ?)", (person, sess[0]["tid"], sess[-1]["tid"], sess[0]["id"],
                                                               sess[-1]["id"], b""))
            con.commit()
    return made


def for_reply(con, memory, person: str, text: str, query_vec=None, k: int = 2, min_score: float = 0.5,
              with_persons: list[str] | None = None, semantic_max_age_days: int | None = None) -> list[dict]:
    """Episoder att påminna tvillingen om inför en replik: de två senaste med personen (senaste veckan), det senaste
    med varje person som nämns ("vad pratade jag och Elton om?", bara för Robin) och upp till k äldre som liknar det
    som sägs nu. Robin (ägaren) får även se samtal med barnen som handlar om ämnet."""
    ensure(con)
    recent = con.execute("SELECT * FROM episoder WHERE person = ? AND sammanfattning != '' AND slut >= ? "
                         "ORDER BY slut DESC LIMIT 2",
                         (person, (datetime.now() - timedelta(days=7)).isoformat(timespec="seconds"))).fetchall()
    out = {r["id"]: dict(r) for r in recent}
    if person == "robin":
        for p in with_persons or []:
            r = con.execute("SELECT * FROM episoder WHERE person = ? AND sammanfattning != '' AND slut >= ? "
                            "ORDER BY slut DESC LIMIT 1",
                            (p.lower(), (datetime.now() - timedelta(days=14)).isoformat(timespec="seconds"))).fetchone()
            if r:
                out[r["id"]] = dict(r)
    if text.strip():
        rows = con.execute("SELECT * FROM episoder WHERE sammanfattning != '' AND length(embedding) > 0"
                           + ("" if person == "robin" else " AND person = ?"),
                           () if person == "robin" else (person,)).fetchall()
        if rows:
            q = query_vec if query_vec is not None else memory._embed([text])[0]
            mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            cos = mat @ q
            cutoff = ((datetime.now() - timedelta(days=semantic_max_age_days)).isoformat(timespec="seconds")
                      if semantic_max_age_days else "")
            picked = 0
            for i in np.argsort(-cos):
                if picked >= k or cos[i] < min_score:
                    break
                if rows[i]["id"] in out or (cutoff and rows[i]["slut"] < cutoff and cos[i] < 0.68):
                    continue
                out[rows[i]["id"]] = dict(rows[i])
                picked += 1
    return sorted(out.values(), key=lambda r: r["slut"])


def prompt_section(eps: list[dict], person: str) -> str:
    if not eps:
        return ""
    lines = []
    old = (datetime.now() - timedelta(days=21)).isoformat(timespec="seconds")
    for e in eps:
        vem = "" if e["person"] == person else f" (med {_namn(e['person'])})"
        gammal = " (gammalt samtal: kan ha ändrats sedan dess, det under 'Saker du vet' gäller nu)" if e["slut"] < old else ""
        line = f"- {tid.relativ(e['start']).capitalize()}{vem}{gammal}: {e['sammanfattning']}"
        if e.get("folj_upp"):
            line += f" Att följa upp: {e['folj_upp']}"
        lines.append(line)
    return ("Tidigare samtal (det här minns du själv; ta gärna upp det om det passar, särskilt sådant att följa upp. "
            "Fakta om familjen tar du från 'Saker du vet', inte härifrån):\n" + "\n".join(lines) + "\n")


def lista(con, person: str | None = None, limit: int = 50) -> list[dict]:
    ensure(con)
    q = "SELECT id, person, start, slut, sammanfattning, folj_upp, amnen FROM episoder WHERE sammanfattning != ''"
    args = []
    if person:
        q += " AND person = ?"
        args.append(person)
    return [dict(r) for r in con.execute(q + " ORDER BY slut DESC LIMIT ?", (*args, limit))]
