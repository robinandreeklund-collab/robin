"""Tvillingens jag-just-nu och kamerans observationer om Robin.

nu_rad (högst 60 ord, i <bakgrund>): humöret (stamning.py), när han senast pratade med just den här personen och om
vad (bara samma person: inget om andras samtal), och för Robin själv vad kameran nyss såg.

Observationer: korta textanteckningar om hur Robin ser ut och vad han gör, gjorda ur kamerabilden efter ett svar
(server.py, högst var tionde minut). Robins beslut 2026-12-06: bara om Robin, i privat-lagret, aldrig om barnen eller
andra, aldrig till någon annan än Robin; inga bilder sparas, och anteckningarna raderas efter 7 dagar (somn.py).
"""
import re
from datetime import datetime, timedelta

from . import db, stamning

ANDRA = re.compile(r"\b(barn|barnet|barnen|kid|kids|child|son|sonen|dotter|dottern|flicka|pojke|girl|boy|kvinna|woman|"
                   r"man bredvid|någon annan|another person|two people|två personer|flera personer|people)\b", re.I)
MAX_ORD = 60


def _tabell(con):
    con.execute("CREATE TABLE IF NOT EXISTS observationer (id INTEGER PRIMARY KEY, tid TEXT NOT NULL, text TEXT NOT NULL)")


def spara_observation(con, text: str) -> bool:
    """Sparar en observation om Robin, eller ingenting om den nämner någon annan (barnen syns ibland i bilden)."""
    from .twin import publik_namn
    t = " ".join((text or "").split())[:200]
    if not t or ANDRA.search(t) or publik_namn(t):  # publik_namn: alla personnamn utom Robin
        return False
    _tabell(con)
    con.execute("INSERT INTO observationer (tid, text) VALUES (?, ?)", (db.now(), t))
    con.commit()
    return True


def senaste_observation(con, timmar: float = 3) -> str | None:
    _tabell(con)
    fran = (datetime.now() - timedelta(hours=timmar)).isoformat(timespec="seconds")
    r = con.execute("SELECT text FROM observationer WHERE tid >= ? ORDER BY id DESC LIMIT 1", (fran,)).fetchone()
    return r[0] if r else None


def senast_observerad(con) -> datetime | None:
    _tabell(con)
    r = con.execute("SELECT tid FROM observationer ORDER BY id DESC LIMIT 1").fetchone()
    return datetime.fromisoformat(r[0][:19]) if r else None


def rensa_observationer(con, dagar: int = 7) -> int:
    _tabell(con)
    gräns = (datetime.now() - timedelta(days=dagar)).isoformat(timespec="seconds")
    n = con.execute("DELETE FROM observationer WHERE tid < ?", (gräns,)).rowcount
    con.commit()
    return n


def _sedan(t: datetime) -> str:
    s = (datetime.now() - t).total_seconds()
    if s < 3600:
        return f"{max(1, int(s // 60))} minuter sedan"
    if s < 86400:
        return f"{int(s // 3600)} timmar sedan"
    return f"{int(s // 86400)} dagar sedan"


def nu_rad(con, listener: str, is_owner: bool, publik: bool) -> str:
    """Jag-just-nu, högst 60 ord."""
    delar = [stamning.beskrivning(con).strip()]
    if not publik:
        try:
            r = con.execute("SELECT slut, amnen FROM episoder WHERE person = ? AND sammanfattning != '' "
                            "ORDER BY slut DESC LIMIT 1", (listener,)).fetchone()
            if r and r["slut"]:
                amnen = (r["amnen"] or "").strip().rstrip(".")
                # bara ämnesorden, uttryckligen inte vad som sades: "saga, kram" blev annars påhittade detaljer
                delar.append(f"Senaste samtalet med hen var för {_sedan(datetime.fromisoformat(r['slut'][:19]))}"
                             + (f" (ämnen: {amnen}; påstå inget om vad som sades utöver det som står i bakgrunden)."
                                if amnen else "."))
        except Exception:  # noqa: BLE001
            pass
        if is_owner:
            if (obs := senaste_observation(con)):
                delar.append(f"Kameran såg nyss: {obs}")
    ord_ = " ".join(delar).split()
    return (" ".join(ord_[:MAX_ORD]) + "\n") if ord_ else ""
