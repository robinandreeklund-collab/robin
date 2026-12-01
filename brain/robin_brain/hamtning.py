"""Hämtningen före varje svar (minnet v2): grind, en inbäddning, sammanvägd sökning, budget. Inga språkmodellanrop.

Grinden (Agent Zero Memory: hoppa över hämtning när repliken inte behöver minne):
  ingen   hälsningar, tack, ja/nej, korta repliker utan fråga: inget minne (underlag förvirrar 9B-modellen)
  om      "vad vet du om ..." : många minnen, lägre tröskel
  forr    frågor om förr ("innan", "förut", "förra veckan", "igår"): även stängda fakta, fler episoder, dagboken
  vanlig  allt annat: få och träffsäkra minnen inom en budget

Allt tidsmäts (last_ms) för minnesprovet.
"""
import re
import time
from dataclasses import dataclass, field

import numpy as np

from . import entiteter, episoder, ordbok, skills

GREETING = re.compile(r"^\s*(hej|hejsan|hallå|tjena|tjenare|god (morgon|kväll|natt|dag)|godnatt|tack|tack så mycket|"
                      r"hejdå|hej då|vi ses|ja|nej|okej|ok|jaha|mm|aha|precis|exakt|bra|vad bra|kul|haha|"
                      r"hej pappa|hej robin)[\s!.,?]*$", re.I)
ABOUT = re.compile(r"vad (vet|minns|kan) du (redan )?(om|egentligen om)|vad har du lärt dig|berätta (vad du vet|om mig)|"
                   r"vem är (jag|min|mina)|vilka är", re.I)
FORR = re.compile(r"\b(innan|förut|tidigare|förra|igår|i förrgår|sist|senast|brukade|förr|för \w+ sedan|i somras|"
                  r"i våras|i höstas|i vintras|då när|när vi|minns du|kommer du ihåg|vad hände|vad pratade|vad gjorde)\b", re.I)


@dataclass
class Underlag:
    gate: str = "vanlig"
    memories: list = field(default_factory=list)
    eps: list = field(default_factory=list)
    dagbok: list = field(default_factory=list)
    skill: dict | None = None
    examples: list = field(default_factory=list)
    ents: list = field(default_factory=list)
    ms: dict = field(default_factory=dict)


def gate(text: str) -> str:
    t = text.strip()
    if not t or GREETING.match(t) or (len(t.split()) <= 2 and "?" not in t):
        return "ingen"
    if ABOUT.search(t):
        return "om"
    if FORR.search(t):
        return "forr"
    return "vanlig"


def prepare(twin, text: str, proactive: bool = False) -> Underlag:
    t0 = time.perf_counter()
    u = Underlag(gate="ingen" if proactive else gate(text))
    con, mem = twin.con, twin.memory

    def lap(name, t):
        u.ms[name] = round((time.perf_counter() - t) * 1000, 1)
        return time.perf_counter()

    t = time.perf_counter()
    u.ents = entiteter.mentions(con, text)
    t = lap("entiteter", t)
    if u.gate != "ingen":
        vec = mem.embed_one(text)  # en gång, delas av allt nedan (och cachad om förhämtningen redan gjort den)
        t = lap("inbaddning", t)
        if u.gate == "om":
            u.memories = mem.search(text, twin.listener, twin.is_owner, k=14, min_score=0.3, vec=vec, ents=u.ents,
                                    budget_chars=2400, track=True)
            if len(u.memories) < 8:  # "vad vet du om mig": fyll på med det säkraste
                have = {m["id"] for m in u.memories}
                u.memories += [m for m in mem.list(limit=40) if m["id"] not in have and
                               (twin.is_owner or m["lager"] == "familj")][:12 - len(u.memories)]
        else:
            # Tröskeln gäller den råa likheten: 0,46 sorterade bort "Robin cyklar istället för att springa" på
            # "Hur tränar jag nu för tiden?" (rå 0,44, men högst sammanvägt). Rankning + budget avgör i stället.
            u.memories = mem.search(text, twin.listener, twin.is_owner, k=6 if u.gate == "forr" else 5,
                                    min_score=0.40, vec=vec, ents=u.ents, include_old=u.gate == "forr",
                                    budget_chars=1400 if u.gate == "forr" else 900, track=True)
        t = lap("minnen", t)
        # Gamla episoder bara vid frågor om förr (eller mycket lika): ett samtal från september om att Robin började
        # springa fick annars 9B att svara att han springer, fast faktaminnet visste att han slutat.
        u.eps = episoder.for_reply(con, mem, twin.listener, text, query_vec=vec, k=3 if u.gate == "forr" else 2,
                                   with_persons=entiteter.names(con, u.ents),
                                   semantic_max_age_days=None if u.gate == "forr" else 21)
        t = lap("episoder", t)
        if u.gate == "forr":
            u.dagbok = _dagbok(con, vec)
            t = lap("dagbok", t)
        try:
            u.skill = skills.choose(mem, text, twin.listener, twin.is_owner)
            u.examples = ordbok.examples_for(con, mem, vec)
        except Exception as e:  # stilen får aldrig stoppa ett svar
            print("stil:", e, flush=True)
        t = lap("stil", t)
    else:
        u.eps = episoder.for_reply(con, mem, twin.listener, "", k=0)  # bara de senaste samtalen (följ upp)
        lap("episoder", t)
    u.ms["totalt"] = round((time.perf_counter() - t0) * 1000, 1)
    return u


def _dagbok(con, vec, k: int = 2) -> list[dict]:
    rows = con.execute("SELECT datum, text, embedding FROM dagbok").fetchall()
    if not rows:
        return []
    mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    sims = mat @ vec
    return [{"datum": rows[i]["datum"], "text": rows[i]["text"]} for i in np.argsort(-sims)[:k] if sims[i] > 0.45]
