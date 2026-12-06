"""Tvillingens humör: en enkel inre stämning som följer med mellan samtalen och märks lite i tonen och rösten.

- energi (0..1): tiden på dygnet (pigg på förmiddagen, lugnare på kvällen, trött sent)
- glad (0..1): ett glidande medel av samtalens stämning: lekfulla och glada skills och glada ord höjer den, tröst och
  tunga ämnen sänker den (han blir lugnare och mer omtänksam, inte sur). Dras sakta tillbaka mot 0,6 över tid.
Sparas i tabellen `stamning` (en rad). Beskrivningen läggs i <bakgrund>; röstens humör väljs av humor_for_rost()
när ingen skill har valt något.
"""
import re
from datetime import datetime

from . import db

GLADA = re.compile(r"(?<![a-zåäö])(kul|roligt|härligt|toppen|grattis|haha|hehe|vann|älskar|mysigt|bra jobbat|yes)", re.I)
TUNGA = re.compile(r"(?<![a-zåäö])(ledsen|tråkigt|jobbigt|ont|rädd|sjuk|orolig|grät|gråter|saknar|stressad|trött på)", re.I)
SKILL_EFFEKT = {"glad": 0.15, "busig": 0.15, "lugn": -0.1, "berattande": 0.0, "bestamd": -0.03, "neutral": 0.0}


def _tabell(con):
    con.execute("CREATE TABLE IF NOT EXISTS stamning (id INTEGER PRIMARY KEY CHECK (id = 1), glad REAL NOT NULL, "
                "uppdaterad TEXT NOT NULL)")


def energi(nu: datetime | None = None) -> float:
    h = (nu or datetime.now()).hour + (nu or datetime.now()).minute / 60
    if h < 6:
        return 0.25
    if h < 9:
        return 0.55 + (h - 6) * 0.08
    if h < 17:
        return 0.8
    if h < 21:
        return 0.8 - (h - 17) * 0.06
    return 0.5 - (h - 21) * 0.08


def hamta(con) -> float:
    _tabell(con)
    r = con.execute("SELECT glad, uppdaterad FROM stamning WHERE id = 1").fetchone()
    if not r:
        return 0.6
    # sakta tillbaka mot 0,6: halveringstid ca 6 timmar
    timmar = max(0.0, (datetime.now() - datetime.fromisoformat(r["uppdaterad"])).total_seconds() / 3600)
    return 0.6 + (float(r["glad"]) - 0.6) * 0.5 ** (timmar / 6)


def uppdatera(con, text: str, skill_humor: str | None) -> float:
    g = hamta(con)
    d = SKILL_EFFEKT.get(skill_humor or "neutral", 0.0)
    if GLADA.search(text or ""):
        d += 0.08
    if TUNGA.search(text or ""):
        d -= 0.12
    g = min(1.0, max(0.0, g + d))
    con.execute("INSERT INTO stamning (id, glad, uppdaterad) VALUES (1, ?, ?) ON CONFLICT(id) DO UPDATE SET glad = ?, "
                "uppdaterad = ?", (g, db.now(), g, db.now()))
    con.commit()
    return g


def beskrivning(con) -> str:
    e, g = energi(), hamta(con)
    # Tröttheten sades högt i nästan varje svar, även efter "säg det inte rakt ut" (Meet-demon 2026-12-06 kl. 01:
    # "just a bit tired" två gånger av sex). Ordet trött/sömnig står därför inte alls här längre: sent på kvällen blir
    # det bara ett kortare och lugnare tempo, och rösten blir lugnare (humor_for_rost).
    tempo = "lite kortare och lugnare än vanligt" if e < 0.4 else "lugnt" if e <= 0.7 else "med energi"
    lynne = "på riktigt bra humör" if g > 0.75 else "stilla och omtänksam" if g < 0.4 else "på bra humör"
    return (f"Ditt humör: {lynne}. Svara {tempo}. Prata inte om hur du mår om ingen frågar. Anpassa dig alltid efter den "
            "du pratar med (är någon ledsen är du varm och lugn).\n")


def humor_for_rost(con) -> str:
    """Röstens humör när ingen skill har valt något."""
    e, g = energi(), hamta(con)
    if g > 0.75 and e > 0.5:
        return "glad"
    if e < 0.4 or g < 0.4:
        return "lugn"
    return "neutral"
