"""Profilen "vem jag är", skriven från minnet (som DeerMems user-/history-sektioner).

Fälten ändras sällan och bara när minnet visar något nytt och tydligt. De står i tvillingens systemprompt, som
cachas, så profilen skrivs om en gång per natt (eller när Robin trycker på knappen), inte efter varje replik.
"""
from . import db, llm

FALT = {
    "vem": "Vem jag är, kort: namn, ålder, var jag bor, familj.",
    "arbete": "Mitt jobb och det jag arbetar med nu (DeerMem: workContext).",
    "personligt": "Intressen, ton, hur jag pratar, vad jag tycker om (personalContext).",
    "just_nu": "Det som upptar mig just nu (topOfMind).",
    "tankestil": "Hur jag tänker och resonerar, hur jag vill att saker förklaras, hur jag fattar beslut (cognitiveStyle).",
    "familj": "Familjen och hur jag är med var och en.",
    "historia": "Bakgrund och uppväxt (longTermBackground).",
}


def get(con) -> dict:
    rows = {r["falt"]: (r["text"], r["uppdaterad"]) for r in con.execute("SELECT * FROM profil")}
    return {k: {"titel": v, "text": rows.get(k, ("", ""))[0], "uppdaterad": rows.get(k, ("", ""))[1]}
            for k, v in FALT.items()}


def prompt_section(con) -> str:
    p = {k: v["text"] for k, v in get(con).items() if v["text"]}
    if not p:
        return ""
    names = {"vem": "Vem du är", "arbete": "Jobb", "personligt": "Personlighet och ton", "just_nu": "Just nu",
             "tankestil": "Tankestil", "familj": "Familjen", "historia": "Bakgrund"}
    return "## Din profil (byggd av det du har lärt dig)\n" + "\n".join(f"- {names[k]}: {t}" for k, t in p.items()) + "\n"


def update(con, client) -> dict:
    """Skriver om fälten från minnet. Ger {fält: ny text} för de fält som ändrades."""
    facts = con.execute("SELECT text, kategori, sakerhet FROM minnen WHERE lager != 'person' OR person = 'robin' "
                        "ORDER BY (kategori = 'rattelse') DESC, sakerhet DESC LIMIT 300").fetchall()
    if not facts:
        return {}
    current = get(con)
    lines = "\n".join(f"- [{f['kategori']}, {f['sakerhet']:.2f}] {f['text']}" for f in facts)
    cur = "\n".join(f"{k}: {v['text'] or '(tomt)'}" for k, v in current.items())
    fields = "\n".join(f"- {k}: {v}" for k, v in FALT.items())
    out = llm.chat_json(
        client,
        "Du underhåller en personprofil för Robins digitala tvilling, skriven i första person ('Jag ...'), på svenska. "
        "Använd bara det som står i minnena; hitta aldrig på. Rättelser väger tyngst. Uppdatera ett fält bara när "
        "minnena tydligt säger något nytt eller annat. Varje fält är 1-3 korta meningar.",
        f"Fälten:\n{fields}\n\nNuvarande profil:\n{cur}\n\nMinnen:\n{lines}\n\n"
        'Svara som {"falt": {"<namn>": {"uppdatera": true/false, "text": "..."}}}.')
    changed = {}
    for k, v in ((out or {}).get("falt") or {}).items():
        if k in FALT and isinstance(v, dict) and v.get("uppdatera") and (v.get("text") or "").strip():
            con.execute("INSERT OR REPLACE INTO profil VALUES (?, ?, ?)", (k, v["text"].strip(), db.now()))
            changed[k] = v["text"].strip()
    con.commit()
    return changed
