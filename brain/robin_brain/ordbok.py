"""Ordboken: ord och uttryck Robin säger mycket oftare än svenskar i allmänhet, och hur han pratar.

Underlaget är det Robin själv har sagt: hans repliker till tvillingen, svaren i träningsrummet, de sparade
yttrandena i twin/voice/samtal/ och utskrifterna av hans Pocket-inspelningar (data/korpus/). Varje ord jämförs med
hur vanligt det är i svenska (wordfreq). Robin bekräftar eller stryker förslagen i appen; bekräftade uttryck står i
tvillingens prompt, strukna står som "säg aldrig".

Här finns också de riktiga exemplen: inför varje svar hämtas några saker Robin faktiskt har sagt som liknar läget,
så att tvillingen kan härma tonen (stil-RAG, se research/traning-av-tvillingen.md).
"""
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import config, db

SAMTAL = Path(config.ROOT).parent / "twin" / "voice" / "samtal"
KORPUS = config.DATA / "korpus"
FILLERS = {"eh", "öh", "ehm", "öhm", "äh", "alltså", "typ", "liksom", "ba", "asså", "liksom", "hmm"}
WORD = re.compile(r"[a-zåäöéü]+")


def corpus(con) -> list[tuple[str, str]]:
    out = []
    for r in con.execute("SELECT text FROM samtal WHERE person = 'robin' AND roll = 'user'"):
        if r["text"] and not r["text"].startswith("["):
            out.append((r["text"], "samtal"))
    for r in con.execute("SELECT robin FROM traning WHERE robin IS NOT NULL AND robin != ''"):
        out.append((r["robin"], "träning"))
    for f in SAMTAL.glob("*/*.txt"):
        out.append((f.read_text(encoding="utf-8"), "inspelning"))
    for f in KORPUS.glob("*.txt") if KORPUS.exists() else []:
        out.append((f.read_text(encoding="utf-8"), "pocket"))
    return out


def _freq_sv(word: str) -> float:
    from wordfreq import zipf_frequency
    return 10 ** zipf_frequency(word, "sv") / 1e9 if zipf_frequency(word, "sv") > 0 else 1e-9


def build(con) -> dict:
    """Räknar om förslagen. Robins egna beslut (ofta/ibland/aldrig) behålls."""
    from wordfreq import zipf_frequency
    texts = [t for t, _ in corpus(con)]
    words = [w for t in texts for w in WORD.findall(t.lower())]
    n = len(words)
    if n < 50:
        return {"ord": n, "forslag": 0}
    uni = Counter(words)
    # Namn (oftast med stor bokstav mitt i en mening: Fredén, Hjo, Crewlo) är inte uttryck: hoppa över dem.
    caps = Counter(m.group(1).lower() for t in texts for m in re.finditer(r"(?<=[A-Za-zåäöÅÄÖé,] )([A-ZÅÄÖ][a-zåäöé]+)", t))
    names = {w for w, c in caps.items() if c >= 0.6 * uni.get(w, c)}
    cands = {}
    for w, c in uni.items():
        if c < 3 or len(w) < 2 or w in names:
            continue
        ratio = math.log((c / n) / _freq_sv(w))
        if ratio > 1.2:
            cands[w] = (c, ratio * math.log(1 + c))
    for size in (2, 3):
        grams = Counter()
        for t in texts:
            ws = WORD.findall(t.lower())
            grams.update(" ".join(ws[i:i + size]) for i in range(len(ws) - size + 1))
        for g, c in grams.items():
            if c < 3:
                continue
            z = [zipf_frequency(w, "sv") for w in g.split()]
            if all(x >= 6.3 for x in z) or any(w in names for w in g.split()):  # bara småord, eller ett namn
                continue
            cands[g] = (c, c * (1 + sum(max(0, 7 - x) for x in z) / size) / 2)
    top = sorted(cands.items(), key=lambda kv: -kv[1][1])[:70]
    for fras, (c, score) in top:
        con.execute("INSERT INTO ordbok (fras, antal, poang, uppdaterad) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(fras) DO UPDATE SET antal = excluded.antal, poang = excluded.poang, "
                    "uppdaterad = excluded.uppdaterad", (fras, c, round(score, 3), db.now()))
    con.commit()
    return {"ord": n, "forslag": len(top)}


def add(con, fras: str) -> None:
    con.execute("INSERT INTO ordbok (fras, antal, poang, status, egen, uppdaterad) VALUES (?, 0, 99, 'ofta', 1, ?) "
                "ON CONFLICT(fras) DO UPDATE SET status = 'ofta', egen = 1", (fras.strip().lower(), db.now()))
    con.commit()


def set_status(con, fras: str, status: str) -> None:
    if status in ("vantar", "ofta", "ibland", "aldrig"):
        con.execute("UPDATE ordbok SET status = ?, uppdaterad = ? WHERE fras = ?", (status, db.now(), fras))
        con.commit()


def listing(con) -> list[dict]:
    return [dict(r) for r in con.execute("SELECT fras, antal, poang, status, egen FROM ordbok ORDER BY poang DESC")]


def next_question(con) -> dict | None:
    r = con.execute("SELECT fras, antal FROM ordbok WHERE status = 'vantar' ORDER BY poang DESC LIMIT 1").fetchone()
    return dict(r) if r else None


def stats(texts: list[str]) -> dict:
    sents = [s for t in texts for s in re.split(r"(?<=[.!?])\s+", t.strip()) if WORD.search(s)]
    words = [w for t in texts for w in WORD.findall(t.lower())]
    if not sents or not words:
        return {"ord_per_mening": 0, "fragor": 0, "fyllnad_per_100": 0, "ord_per_replik": 0}
    return {
        "ord_per_mening": round(len(words) / len(sents), 1),
        "fragor": round(sum(s.strip().endswith("?") for s in sents) / len(sents), 2),
        "fyllnad_per_100": round(100 * sum(w in FILLERS for w in words) / len(words), 1),
        "ord_per_replik": round(len(words) / max(1, len(texts)), 1),
    }


def compare(con) -> dict:
    robin = [t for t, _ in corpus(con)]
    twin = [r["text"] for r in con.execute(
        "SELECT text FROM samtal WHERE person = 'robin' AND roll = 'assistant' AND text != '' ORDER BY id DESC LIMIT 200")]
    return {"robin": stats(robin), "tvilling": stats(twin)}


def prompt_section(con) -> str:
    often = [r["fras"] for r in con.execute("SELECT fras FROM ordbok WHERE status IN ('ofta', 'ibland') ORDER BY poang DESC LIMIT 25")]
    never = [r["fras"] for r in con.execute("SELECT fras FROM ordbok WHERE status = 'aldrig' LIMIT 25")]
    out = ""
    if often:
        out += "## Ord och uttryck du brukar använda\nAnvänd dem naturligt när de passar, inte i varje mening: " + \
            ", ".join(f"\"{f}\"" for f in often) + ".\n"
    if never:
        out += "Säg aldrig: " + ", ".join(f"\"{f}\"" for f in never) + ".\n"
    return out


# ---------------- riktiga exempel (stil-RAG) ----------------
def build_examples(con, memory) -> int:
    have = {r["text"] for r in con.execute("SELECT text FROM exempel")}
    new = []
    for t, src in corpus(con):
        for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])", t.strip()) if len(t) > 300 else [t.strip()]:
            if 5 <= len(WORD.findall(s)) <= 60 and s not in have:
                new.append((s, src))
                have.add(s)
    for i in range(0, len(new), 32):
        batch = new[i:i + 32]
        vecs = memory._embed([s for s, _ in batch])
        con.executemany("INSERT OR IGNORE INTO exempel (text, kalla, embedding) VALUES (?, ?, ?)",
                        [(s, src, v.tobytes()) for (s, src), v in zip(batch, vecs)])
    con.commit()
    return len(new)


_EX_CACHE: dict = {"n": -1}


def examples_for(con, memory, query_vec: np.ndarray, k: int = 3) -> list[str]:
    n = con.execute("SELECT COUNT(*) FROM exempel").fetchone()[0]
    if n == 0:
        return []
    if _EX_CACHE["n"] != n:
        rows = con.execute("SELECT text, embedding FROM exempel").fetchall()
        _EX_CACHE.update(n=n, texts=[r["text"] for r in rows],
                         mat=np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]))
    sims = _EX_CACHE["mat"] @ query_vec
    return [_EX_CACHE["texts"][i] for i in np.argsort(-sims)[:k] if sims[i] > 0.35]
