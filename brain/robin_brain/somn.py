"""Sömnen: minnets nattliga konsolidering (Letta sleep-time compute, LightMem, Anthropics "dreaming").

Körs en gång per natt när ingen har pratat på en stund (traning_api.py), aldrig under ett samtal: då är grafikkortet
ledigt och en större modell kan användas (config.SOMN_MODEL). Steg:
1. dubbletter: nästan samma faktum två gånger slås ihop (det säkraste blir kvar, det andra stängs)
2. motsägelser per entitet: över hela historiken, inte bara inom ett samtal (bakgrund.py gör det per samtal)
3. entiteter: samma person/djur/plats under två namn slås ihop ("Elle" och "Ellie"), hörfel och smeknamn sparas
4. dagbok: varje dag med samtal får en kort dagbokstext (sökbar, för "vad gjorde vi i somras?")
5. kärnlagret: "det viktigaste just nu" (löften, planer, det som händer snart), litet, alltid med i prompten
6. blekna: gamla, osäkra, aldrig använda åsikter/beteenden stängs (aldrig fakta om familjen)
"""
import json
from datetime import datetime, timedelta

import numpy as np

from . import config, db, entiteter, llm, nu, tid

M = lambda: config.SOMN_MODEL  # noqa: E731


def dags(con, last_activity: str) -> bool:
    """Dags att sova? Ingen sömn senaste 20 h, och tyst i 30 min på natten eller 3 h när som helst."""
    r = con.execute("SELECT MAX(tid) FROM somn").fetchone()[0]
    now = datetime.now()
    if r and (now - datetime.fromisoformat(r)).total_seconds() < 20 * 3600:
        return False
    idle = (now - datetime.fromisoformat(last_activity)).total_seconds()
    return (idle > 1800 and now.hour < 6) or idle > 3 * 3600


def _valid(con):
    return con.execute("SELECT id, text, embedding, sakerhet, kategori, giltig_fran, lager, person, atkomster, skapad "
                       "FROM minnen WHERE giltig_till IS NULL").fetchall()


def dubbletter(con, client, memory) -> int:
    rows = _valid(con)
    if len(rows) < 2:
        return 0
    mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    sims = mat @ mat.T
    np.fill_diagonal(sims, 0)
    from .memory import same_names
    gone, sure, ask = set(), [], []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if sims[i, j] >= 0.95 and same_names(con, rows[i]["text"], rows[j]["text"]):
                sure.append((i, j))
            elif sims[i, j] >= 0.86:
                ask.append((i, j))  # olika namn eller bara lika: modellen avgör
    # en ja/nej-fråga per par: med en numrerad lista svarade 9B "inga" även på uppenbara dubbletter
    for i, j in sorted(ask, key=lambda p: -sims[p])[:40]:
        if _ja(client, "Säger A och B samma faktum (bara med olika ord)? Svara JA om de betyder samma sak, även om "
               "den ena har lite fler detaljer. Svara NEJ om de handlar om olika saker eller olika personer.",
               f"A: {rows[i]['text']}\nB: {rows[j]['text']}"):
            sure.append((i, j))
    n = 0
    for i, j in sure:
        a, b = rows[i], rows[j]
        if a["id"] in gone or b["id"] in gone:
            continue
        keep, drop = (a, b) if (a["sakerhet"], len(a["text"])) >= (b["sakerhet"], len(b["text"])) else (b, a)
        con.execute("UPDATE minnen SET sakerhet = MIN(0.99, sakerhet + 0.05), atkomster = atkomster + ? WHERE id = ?",
                    (drop["atkomster"], keep["id"]))
        con.execute("INSERT OR IGNORE INTO minne_entitet (minne_id, entitet_id) SELECT ?, entitet_id FROM minne_entitet "
                    "WHERE minne_id = ?", (keep["id"], drop["id"]))
        memory.close(drop["id"], ersatt_av=keep["id"], commit=False)
        gone.add(drop["id"])
        n += 1
    con.commit()
    return n


def motsagelser(con, client, memory, max_pairs: int = 80) -> int:
    """Motsägelser över hela minnet (inte bara inom ett samtal): par där det nya är senare än det gamla, samma
    specifika entitet eller lika betydelse, en ja/nej-fråga per par (bakgrund.supersedes)."""
    from . import bakgrund
    rows = con.execute("SELECT id, text, embedding, giltig_fran FROM minnen WHERE giltig_till IS NULL").fetchall()
    pairs = [(o, n, s) for o, n, s in bakgrund.candidates(con, rows, rows, per_new=4)
             if o["id"] != n["id"] and ((o["giltig_fran"] or "") < (n["giltig_fran"] or "")
                                        or (o["giltig_fran"] == n["giltig_fran"] and o["id"] < n["id"]))]
    pairs = sorted(pairs, key=lambda p: -p[2])[:max_pairs]
    closed, done = 0, set()
    for o, n, _ in pairs:
        if o["id"] in done or n["id"] in done:
            continue
        if bakgrund.should_close(client, o["text"], o["giltig_fran"], n["text"], n["giltig_fran"], M()):
            memory.close(o["id"], nar=n["giltig_fran"], ersatt_av=n["id"], commit=False)
            memory.notera_krock(o["id"], n["id"])  # Robin får frågan vad som gäller
            done.add(o["id"])
            closed += 1
    con.commit()
    return closed


def _ja(client, system: str, user: str) -> bool:
    out = llm.chat_json(client, system, user + '\n\nSvara som {"svar": "JA"} eller {"svar": "NEJ"}.',
                        temperature=0.0, max_tokens=20, model=M())
    return isinstance(out, dict) and str(out.get("svar", "")).strip().upper().startswith("JA")


def _lika_namn(a: str, b: str) -> bool:
    import difflib
    a, b = a.lower(), b.lower()
    if min(len(a), len(b)) < 3:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75 or a.startswith(b) or b.startswith(a)


def entitetsfusion(con, client) -> int:
    """Samma person/djur/plats under två namn ("Elle"/"Ellie", "Polis"/"Polisen"). Bara namn som liknar varandra som
    text och har samma typ prövas, en ja/nej-fråga per par. (Med en numrerad lista blandade 9B ihop numren och slog
    ihop Crewlo med "Tvillingen", Tula med Hjo och Evelina med "Sjukt barn".)"""
    ents = [e for e in entiteter.lista(con) if e["typ"] in ("person", "djur", "plats", "organisation")]
    pairs = [(a, b) for k, a in enumerate(ents) for b in ents[k + 1:]
             if a["typ"] == b["typ"] and _lika_namn(a["namn"], b["namn"])][:30]
    n, gone = 0, set()
    for a, b in pairs:
        if a["id"] in gone or b["id"] in gone:
            continue
        short, long_ = sorted((a, b), key=lambda e: len(e["namn"]))
        if a["typ"] == "person" and long_["namn"].lower().startswith(short["namn"].lower() + " "):
            # förnamn + efternamn ("Robin Fröjd" = Robin): samma person, det långa namnet blir ett alias
            entiteter.merge(con, short["id"], long_["id"])
            gone.add(long_["id"])
            n += 1
            continue
        if _ja(client, "Är det här samma person, djur, plats eller organisation i en svensk familjs samtal, bara "
               "stavat olika, ett smeknamn eller ett hörfel från taligenkänningen? Svara NEJ om det kan vara två "
               "olika (två olika personer, en person och en plats).", f"A: {a['namn']} ({a['typ']})\n"
               f"B: {b['namn']} ({b['typ']})"):
            keep, drop = (a, b) if a["antal"] >= b["antal"] else (b, a)
            entiteter.merge(con, keep["id"], drop["id"])
            gone.add(drop["id"])
            n += 1
    con.commit()
    return n


def dagbok(con, client, memory) -> int:
    today = datetime.now().date().isoformat()
    have = {r[0] for r in con.execute("SELECT datum FROM dagbok")}
    days: dict[str, list] = {}
    for e in con.execute("SELECT person, start, sammanfattning FROM episoder WHERE sammanfattning != '' ORDER BY start"):
        d = e["start"][:10]
        if d != today and d not in have:
            days.setdefault(d, []).append(e)
    n = 0
    for d, eps in list(days.items())[-30:]:
        txt = "\n".join(f"- med {e['person'].capitalize()}: {e['sammanfattning']}" for e in eps)
        out = llm.chat(client, "Skriv en kort dagbokstext (2-3 meningar, jag-form, som Robins tvilling) om dagen: vad "
                       "familjen pratade om, gjorde och planerade. Bara det som står, inget påhittat.",
                       f"{tid.datum_text(datetime.fromisoformat(d).date(), True)}:\n{txt}", temperature=0.3,
                       max_tokens=300, model=M())
        if out:
            con.execute("INSERT OR REPLACE INTO dagbok VALUES (?, ?, ?, ?)",
                        (d, out, memory.embed_one(out).astype(np.float32).tobytes(), db.now()))
            n += 1
    con.commit()
    return n


def karna(con, client) -> int:
    week = (datetime.now() - timedelta(days=7)).isoformat(timespec="seconds")
    eps = con.execute("SELECT person, start, folj_upp FROM episoder WHERE folj_upp != '' AND slut >= ? ORDER BY slut",
                      (week,)).fetchall()
    plans = con.execute("SELECT text, lager, person FROM minnen WHERE giltig_till IS NULL AND kategori = 'mal' "
                        "ORDER BY COALESCE(uppdaterad, skapad) DESC LIMIT 25").fetchall()
    used = con.execute("SELECT text, lager, person FROM minnen WHERE giltig_till IS NULL AND lager != 'privat' "
                       "ORDER BY atkomster DESC, sakerhet DESC LIMIT 15").fetchall()
    if not (eps or plans or used):
        return 0
    txt = (f"Idag: {tid.datum_text(datetime.now().date(), True)}.\n\nAtt följa upp (senaste veckan):\n"
           + "\n".join(f"- ({e['start'][:10]}, med {e['person']}) {e['folj_upp']}" for e in eps)
           + "\n\nPlaner och löften:\n" + "\n".join(f"- [{p['person'] if p['lager'] == 'person' else 'alla'}] {p['text']}"
                                                    for p in plans)
           + "\n\nOfta använda fakta:\n" + "\n".join(f"- [{u['person'] if u['lager'] == 'person' else 'alla'}] {u['text']}"
                                                    for u in used))
    out = llm.chat_json(client, "Gör tvillingens lista 'det viktigaste just nu': högst 8 korta punkter om sådant som "
                        "är aktuellt nu eller snart (löften, planer, saker som händer snart, något någon väntar på). "
                        "Inget som redan har passerat. 'galler' är 'alla' eller namnet på den det bara gäller (då får "
                        "bara den personen och Robin se den).", txt +
                        '\n\nSvara som {"punkter": [{"text": "...", "galler": "alla"}]}.', temperature=0.2,
                        max_tokens=700, model=M())
    pts = (out or {}).get("punkter", []) if isinstance(out, dict) else []
    if not pts:
        return 0
    con.execute("DELETE FROM karna")
    for p in pts[:8]:
        if not isinstance(p, dict) or not p.get("text"):
            continue
        g = str(p.get("galler") or "alla").lower()
        con.execute("INSERT INTO karna (text, lager, person, uppdaterad) VALUES (?, ?, ?, ?)",
                    (p["text"].strip(), "familj" if g == "alla" else "person", "robin" if g == "alla" else g, db.now()))
    con.commit()
    return len(pts[:8])


def blekna(con, memory) -> int:
    cut = (datetime.now() - timedelta(days=90)).isoformat(timespec="seconds")
    rows = con.execute("SELECT id FROM minnen WHERE giltig_till IS NULL AND atkomster = 0 AND sakerhet < 0.6 "
                       "AND kategori IN ('asikt', 'beteende', 'preferens') AND skapad < ?", (cut,)).fetchall()
    for r in rows:
        memory.close(r["id"], commit=False)
    con.commit()
    return len(rows)


def sjalvkoll(con, client, memory, max_svar: int = 40, dagar: int = 1) -> dict:
    """Metakognition (nattligt, kontrollerat mot minnet): de konkreta faktapåståendena i det senaste dygnets svar
    (inte publiken) prövas mot minnena. Det som inte har stöd sparas i tabellen sjalvkoll, så att påhitt syns och kan
    rättas i träningsrummet. Tvillingen själv läser inte tabellen: en lista med egna påhitt i prompten upprepades."""
    con.execute("CREATE TABLE IF NOT EXISTS sjalvkoll (id INTEGER PRIMARY KEY, tid TEXT NOT NULL, samtal_id INTEGER, "
                "person TEXT, pastaende TEXT NOT NULL, stod INTEGER NOT NULL, minne_id INTEGER)")
    sist = con.execute("SELECT COALESCE(MAX(samtal_id), 0) FROM sjalvkoll").fetchone()[0]
    sedan = (datetime.now() - timedelta(days=dagar)).isoformat(timespec="seconds")
    svar = con.execute("SELECT id, person, text FROM samtal WHERE roll = 'assistant' AND person != 'publik' AND id > ? "
                       "AND tid >= ? AND length(text) > 40 ORDER BY id DESC LIMIT ?", (sist, sedan, max_svar)).fetchall()
    n = utan = 0
    for s in svar:
        ut = llm.chat_json(client, "Lista högst tre konkreta faktapåståenden i texten om Robin, familjen, vänner eller "
                           "deras liv (vad någon gjort, heter, gillar, ska göra). Inte åsikter, frågor, känslor eller "
                           "allmän kunskap. Tom lista om det inte finns några.",
                           s["text"] + '\n\nSvara som {"pastaenden": ["..."]}.', temperature=0.1, max_tokens=300, model=M())
        lista = next((v for v in ut.values() if isinstance(v, list)), []) if isinstance(ut, dict) else []  # "påståenden"
        for p in lista[:3]:
            if not isinstance(p, str) or len(p) < 8:
                continue
            traff = memory.search(p, "robin", True, k=3, min_score=0.35, sortera=True)
            stod = bool(traff) and _ja(client, "Stöds påståendet av minnena (samma sak, inte bara samma ämne)? "
                                       "Svara bara ja eller nej.",
                                       f"Påstående: {p}\nMinnen:\n" + "\n".join(f"- {t['text']}" for t in traff))
            con.execute("INSERT INTO sjalvkoll (tid, samtal_id, person, pastaende, stod, minne_id) VALUES (?, ?, ?, ?, ?, ?)",
                        (db.now(), s["id"], s["person"], p, int(stod), traff[0]["id"] if traff and stod else None))
            n += 1
            utan += 0 if stod else 1
    con.commit()
    return {"kontrollerade": n, "utan_stod": utan}


def kor(con, client, memory) -> dict:
    entiteter.seed(con)
    res = {}
    for name, fn in [("dubbletter", lambda: dubbletter(con, client, memory)),
                     ("entiteter", lambda: entitetsfusion(con, client)),
                     ("motsagelser", lambda: motsagelser(con, client, memory)),
                     ("dagbok", lambda: dagbok(con, client, memory)),
                     ("karna", lambda: karna(con, client)),
                     ("blekna", lambda: blekna(con, memory)),
                     ("sjalvkoll", lambda: sjalvkoll(con, client, memory)),
                     ("observationer", lambda: nu.rensa_observationer(con))]:  # Robins beslut: max 7 dagar
        try:
            res[name] = fn()
        except Exception as e:  # ett steg som fallerar får inte stoppa resten
            res[name] = f"fel: {type(e).__name__}: {e}"
    con.execute("INSERT INTO somn (tid, resultat) VALUES (?, ?)", (db.now(), json.dumps(res, ensure_ascii=False)))
    con.commit()
    return res
