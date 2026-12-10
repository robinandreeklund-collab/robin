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


# Bara tydliga syftningsord: "det", "den", "då" finns i nästan varje fråga och drog annars med förra ämnet vid ämnesbyten.
SYFTAR = re.compile(r"(han|hon|hen|hans|hennes|honom|henne|deras|där|dit|därifrån|dess)", re.I)
PLATS = re.compile(r"(där|dit|därifrån|då)", re.I)


def sokfraga(text: str, forra: str = "", ents: list | None = None) -> str:
    """Sökfrågan för minnet. En följdfråga ('Vad heter hans kompisar?', 'Var sov ni natten innan?') säger inte vem
    eller vad den gäller; det står i förra repliken. Med syftningsord, ett inledande 'och/men/eller' eller högst fyra
    ord söks förra repliken + frågan, utom när frågan själv nämner en känd person (och inte syftar på en plats eller
    tid). Mätt (minnessok/foljd.py): följdfrågor R@1 0,66 -> 0,81 och R@5 0,93 -> 0,95; ämnesbyten oförändrade."""
    t = (text or "").strip()
    f = (forra or "").strip()
    if not f or not t:
        return t
    if not (SYFTAR.search(t) or re.match(r"(och|men|eller)", t, re.I) or len(t.split()) <= 4):
        return t
    if ents and not PLATS.search(t):
        return t
    return f"{f} {t}"


def personlig(text: str, lyssnare: str) -> str:
    """Pronomen i sökfrågan blir namn: minnena är skrivna med namn ('Elton tycker om hamburgare'), så Eltons 'Vad
    gillar jag för mat?' hittade förut Tulas och Evelinas matminnen. jag/mig -> lyssnaren, min/mitt/mina ->
    lyssnarens; för alla utom Robin själv blir du/dig -> Robin (tvillingen). Mätt på de handskrivna frågorna med
    frågeställare: barnen R@1 0,57 -> 0,67 och R@5 0,80 -> 0,97, vuxna R@5 0,93 -> 0,97."""
    n = (lyssnare or "").strip().capitalize()
    if not n or not text:
        return text
    t = re.sub(r"(?<![\wåäö])(jag|mig)(?![\wåäö])", n, text, flags=re.I)
    t = re.sub(r"(?<![\wåäö])(min|mitt|mina)(?![\wåäö])", n + "s", t, flags=re.I)
    if n.lower() != "robin":
        t = re.sub(r"(?<![\wåäö])(du|dig)(?![\wåäö])", "Robin", t, flags=re.I)
        t = re.sub(r"(?<![\wåäö])(din|ditt|dina)(?![\wåäö])", "Robins", t, flags=re.I)
    return t


@dataclass
class Underlag:
    gate: str = "vanlig"
    memories: list = field(default_factory=list)
    eps: list = field(default_factory=list)
    dagbok: list = field(default_factory=list)
    livslogg: list = field(default_factory=list)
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


def forra_replik(twin, max_s: float = 600) -> str:
    """Personens förra replik i samtalet, om den kom inom tio minuter (annars är det ett nytt samtal)."""
    sen = getattr(twin, "_senast", {}) or {}
    return sen.get("user", "") if time.time() - getattr(twin, "_senast_t", 0) < max_s else ""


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
        # följdfrågor: förra repliken säger vem/vad det gäller; pronomen blir namn ("jag" = den som pratar)
        sok = personlig(sokfraga(text, forra_replik(twin), u.ents), twin.listener)
        vec = mem.embed_one(sok)  # en gång, delas av allt nedan (och cachad om förhämtningen redan gjort den)
        t = lap("inbaddning", t)
        pub = twin.listener == "publik"  # främlingar: inga minnen, episoder eller livslogg (twin._context)
        if pub:
            demo = getattr(twin, "demo_minne", None)  # demons egen databas, aldrig den riktiga
            u.memories = [{**m, "demo": True} for m in demo.search(sok, twin.listener, False, k=7, min_score=-1, vec=vec,
                                                                   budget_chars=2000)] if demo else []
        elif u.gate == "om":
            u.memories = mem.search(sok, twin.listener, twin.is_owner, k=14, min_score=0.3, vec=vec, ents=u.ents,
                                    budget_chars=2400, track=not twin.skugga)
            if len(u.memories) < 8:  # "vad vet du om mig": fyll på med det säkraste
                have = {m["id"] for m in u.memories}
                u.memories += [m for m in mem.list(limit=40) if m["id"] not in have and
                               (twin.is_owner or m["lager"] == "familj")][:12 - len(u.memories)]
        else:
            # Tröskeln gäller den råa likheten: 0,46 sorterade bort "Robin cyklar istället för att springa" på
            # "Hur tränar jag nu för tiden?" (rå 0,44, men högst sammanvägt). Rankning + budget avgör i stället.
            u.memories = mem.search(sok, twin.listener, twin.is_owner, k=8,
                                    min_score=0.40, vec=vec, ents=u.ents, include_old=u.gate == "forr",
                                    budget_chars=2000 if u.gate == "forr" else 1600, track=not twin.skugga)
        t = lap("minnen", t)
        if not pub:
            # Gamla episoder bara vid frågor om förr (eller mycket lika): ett samtal från september om att Robin började
            # springa fick annars 9B att svara att han springer, fast faktaminnet visste att han slutat.
            u.eps = episoder.for_reply(con, mem, twin.listener, text, query_vec=vec, k=3 if u.gate == "forr" else 2,
                                       with_persons=entiteter.names(con, u.ents),
                                       semantic_max_age_days=None if u.gate == "forr" else 21)
            t = lap("episoder", t)
            u.livslogg = livslogg(con, vec, text, twin.is_owner, u.gate)
            t = lap("livslogg", t)
            if u.gate == "forr":  # tvillingens egen dagbok: en dag räcker när livsloggen redan har veckan
                u.dagbok = _dagbok(con, vec, k=1 if u.livslogg else 2)
                t = lap("dagbok", t)
        try:
            if not getattr(twin, "demo_minne", None):  # demon: inga färdiga instruktioner, bara det minnet ger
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


MANADER = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti", "september", "oktober",
           "november", "december"]
MANAD = re.compile(r"\b(" + "|".join(MANADER) + r")\b(?:\s+(20\d\d))?", re.I)
ARSTID = {"i somras": (6, 8), "i våras": (3, 5), "i höstas": (9, 11), "i vintras": (12, 2), "i julas": (12, 12),
          "på sportlovet": (2, 3), "på höstlovet": (10, 11), "på påsklovet": (3, 4)}


def livslogg(con, vec, text: str, is_owner: bool, gate: str) -> list[dict]:
    """Livsloggen (veckor ur Robins chattar): vid frågor om förr, när en månad eller årstid nämns, eller när en vecka
    är mycket lik frågan. Barnen och andra får bara familjedelen; Robin även den privata."""
    try:
        rows = con.execute("SELECT fran, till, text, privat, embedding, emb_privat FROM livslogg").fetchall()
    except Exception:
        return []
    if not rows or gate == "ingen":
        return []
    from datetime import date
    idag = date.today()
    period = None
    tl = text.lower()
    bak = 1 if re.search(r"förra året|i fjol|ifjol|året innan", tl) else (2 if "för två år sedan" in tl else 0)
    if (m := MANAD.search(text)):
        mån = MANADER.index(m.group(1).lower()) + 1
        år = int(m.group(2)) if m.group(2) else (idag.year - bak if bak else
                                                  (idag.year if mån <= idag.month else idag.year - 1))
        period = [(år, mån)]
    else:
        for fras, (a, b) in ARSTID.items():
            if fras in tl:
                år = (idag.year if (a <= idag.month or a > b) else idag.year - 1) - bak
                mån = list(range(a, b + 1)) if a <= b else [12, 1, 2]
                period = [((år - 1) if (x == 12 and a > b) else år, x) for x in mån]
                break
    def i_period(r):
        f, t = r["fran"], r["till"]
        return any(f[:7] <= f"{y}-{mo:02d}" <= t[:7] for y, mo in period)
    kand = [r for r in rows if i_period(r)] if period else rows
    if not kand:
        return []
    mat = np.stack([np.frombuffer(r["emb_privat" if is_owner else "embedding"], dtype=np.float32) for r in kand])
    sims = mat @ vec
    order = np.argsort(-sims)
    if period:
        valda = [i for i in order[:2]]
    elif gate == "forr":
        valda = [i for i in order[:2] if sims[i] > 0.45]
    else:
        valda = [i for i in order[:1] if sims[i] > 0.62]
    out = []
    for i in valda:
        r = kand[i]
        def kort(s, n):  # kontexten är 12k token: en vecka får ta högst några hundra tecken
            return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"
        txt = kort(r["text"], 400) + ((" (Privat, bara för Robin: " + kort(r["privat"], 260) + ")")
                                      if is_owner and r["privat"] else "")
        if txt.strip():
            out.append({"fran": r["fran"], "till": r["till"], "text": txt})
    return out


def _dagbok(con, vec, k: int = 2) -> list[dict]:
    rows = con.execute("SELECT datum, text, embedding FROM dagbok").fetchall()
    if not rows:
        return []
    mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    sims = mat @ vec
    return [{"datum": rows[i]["datum"], "text": rows[i]["text"]} for i in np.argsort(-sims)[:k] if sims[i] > 0.45]
