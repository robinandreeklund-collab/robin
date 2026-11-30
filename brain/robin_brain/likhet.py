"""Likhetsprovet: hur lik Robin är tvillingen, lager för lager (research/traning-av-tvillingen.md §6).

- fakta:    frågor gjorda av minnena (kunskap, relation, preferens); tvillingen svarar som i ett vanligt samtal
            (med minnessökningen), och en domare (språkmodellen) avgör om svaret stämmer.
- asikter:  ställningstaganden ur minnet; stämmer tvillingens svar med Robins åsikt?
- stil:     andelen "Det var rätt" i Rätta mig (senaste 40)
- beteende: samma, men för teman om familj, tröst och föräldraskap
- sprak:    hur nära tvillingens meningslängd, frågor och fyllnadsord ligger Robins (ordbok.compare)
- rost:     röstlikhet mellan tvillingens röst och Robins (röstservern), om den kör
Gester mäts inte automatiskt.
"""
import json
import random

from . import db, llm, ordbok

BETEENDE_TEMAN = ("evelina", "elton", "ellie", "tula", "foraldraskap", "trost")


def _judge(client, rows: list[tuple[str, str, str]]) -> list[bool]:
    if not rows:
        return []
    items = "\n".join(f"{i + 1}. Fråga: {q}\n   Rätt (Robin): {a}\n   Tvillingen: {t}" for i, (q, a, t) in enumerate(rows))
    out = llm.chat_json(client, "Du är en noggrann domare. Stämmer tvillingens svar i sak med Robins? Små skillnader i "
                        "ordval spelar ingen roll; fel fakta, motsatt åsikt eller 'vet inte' räknas som fel.",
                        items + '\n\nSvara som {"ratt": [true, false, ...]} i samma ordning.', max_tokens=400)
    v = (out or {}).get("ratt") or []
    return [bool(x) for x in v][:len(rows)] + [False] * (len(rows) - len(v))


def _quiz(con, client, twin, kategorier: tuple, n: int) -> tuple[float | None, int]:
    facts = [dict(r) for r in con.execute(
        f"SELECT text FROM minnen WHERE kategori IN ({','.join('?' * len(kategorier))}) AND sakerhet >= 0.6",
        kategorier)]
    if len(facts) < 3:
        return None, len(facts)
    facts = random.sample(facts, min(n, len(facts)))
    qa = llm.chat_json(client, "Gör en kort fråga till Robin (du-form) för varje påstående, som påståendet besvarar.",
                       "\n".join(f"{i + 1}. {f['text']}" for i, f in enumerate(facts)) +
                       '\n\nSvara som {"fragor": ["...", ...]} i samma ordning.', max_tokens=800)
    qs = ((qa or {}).get("fragor") or [])[:len(facts)]
    rows = [(q, f["text"], twin.answer_once(q, 0.3)) for q, f in zip(qs, facts)]
    ok = _judge(client, rows)
    return (sum(ok) / len(ok) if ok else None), len(ok)


def _ratta_share(con, teman: tuple | None = None) -> tuple[float | None, int]:
    sql = "SELECT val FROM traning WHERE ovning = 'ratta' AND besvarad IS NOT NULL"
    args = []
    if teman:
        sql += f" AND tema IN ({','.join('?' * len(teman))})"
        args = list(teman)
    vals = [r["val"] for r in con.execute(sql + " ORDER BY id DESC LIMIT 40", args)]
    return (sum(v == "ratt" for v in vals) / len(vals) if len(vals) >= 3 else None), len(vals)


def _sprak(con) -> float | None:
    c = ordbok.compare(con)
    r, t = c["robin"], c["tvilling"]
    if not r["ord_per_mening"] or not t["ord_per_mening"]:
        return None
    diffs = [abs(r[k] - t[k]) / max(r[k], t[k], 0.01) for k in ("ord_per_mening", "fragor", "fyllnad_per_100", "ord_per_replik")]
    return max(0.0, 1 - sum(diffs) / len(diffs))


def run(con, client, twin, voice_score=None) -> dict:
    res = {}
    for key, fn in (
        ("fakta", lambda: _quiz(con, client, twin, ("kunskap", "relation", "preferens", "rattelse"), 12)),
        ("asikter", lambda: _quiz(con, client, twin, ("asikt",), 8)),
        ("stil", lambda: _ratta_share(con)),
        ("beteende", lambda: _ratta_share(con, BETEENDE_TEMAN)),
    ):
        try:
            v, n = fn()
        except Exception as e:
            v, n = None, 0
            print("likhet:", key, e, flush=True)
        res[key] = {"varde": None if v is None else round(v * 100), "underlag": n}
    s = _sprak(con)
    res["sprak"] = {"varde": None if s is None else round(s * 100), "underlag": None}
    if voice_score is not None:
        try:
            v = voice_score()
            res["rost"] = {"varde": None if v is None else round(v * 100), "underlag": 1}
        except Exception:
            res["rost"] = {"varde": None, "underlag": 0}
    vals = [x["varde"] for x in res.values() if x["varde"] is not None]
    total = round(sum(vals) / len(vals)) if vals else None
    out = {"tid": db.now(), "lager": res, "totalt": total}
    con.execute("INSERT INTO likhet (tid, resultat) VALUES (?, ?)", (out["tid"], json.dumps(out, ensure_ascii=False)))
    con.commit()
    return out


def history(con, limit: int = 20) -> list[dict]:
    return [json.loads(r["resultat"]) for r in con.execute("SELECT resultat FROM likhet ORDER BY id DESC LIMIT ?", (limit,))]
