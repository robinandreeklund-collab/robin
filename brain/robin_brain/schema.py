"""Barnens skolscheman från Vklass (iCal-prenumerationer), så att tvillingen vet vilka lektioner de har.

Länkarna är privata och ligger i brain/data/scheman.json (gitignorerad): {"ellie": "https://cal.vklass.se/...ics", ...}
(webcal:// fungerar också). Kalendrarna hämtas högst var sjätte timme och sparas i brain/data/scheman/; går
hämtningen inte används den senast sparade.
"""
import json
import re
import time
import urllib.request
from datetime import date, datetime, timedelta

from . import config

LANKAR = config.DATA / "scheman.json"
CACHE = config.DATA / "scheman"
MAX_ALDER = 6 * 3600
VECKODAGAR = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]


def barn() -> list[str]:
    try:
        return list(json.loads(LANKAR.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return []


def _ics(vem: str) -> str:
    fil = CACHE / f"{vem}.ics"
    if fil.exists() and time.time() - fil.stat().st_mtime < MAX_ALDER:
        return fil.read_text(encoding="utf-8")
    url = json.loads(LANKAR.read_text(encoding="utf-8"))[vem].replace("webcal://", "https://", 1)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "schema/1.0"}), timeout=15) as r:
            text = r.read().decode("utf-8", "replace")
        if "BEGIN:VCALENDAR" not in text:
            raise ValueError("inte en kalender")
        CACHE.mkdir(parents=True, exist_ok=True)
        fil.write_text(text, encoding="utf-8")
        return text
    except (OSError, ValueError):
        if fil.exists():
            return fil.read_text(encoding="utf-8")
        raise


def _tid(v: str) -> datetime | date:
    v = v.strip().rstrip("Z")  # Vklass skriver lokal tid (TZID=W. Europe Standard Time)
    return datetime.strptime(v, "%Y%m%dT%H%M%S") if "T" in v else datetime.strptime(v, "%Y%m%d").date()


def _amne(s: str) -> str:
    """'Samhällsorienterande ämnen (2E__SO)\\nSO \\nCE' -> 'Samhällsorienterande ämnen'."""
    s = s.replace("\\n", "\n").replace("\\,", ",").replace("\\;", ";").split("\n")[0]
    return re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()


def handelser(vem: str) -> list[dict]:
    rader = re.sub(r"\r?\n[ \t]", "", _ics(vem)).splitlines()  # vikta rader
    ut, e = [], None
    for rad in rader:
        if rad == "BEGIN:VEVENT":
            e = {}
        elif rad == "END:VEVENT" and e is not None:
            if "start" in e:
                ut.append(e)
            e = None
        elif e is not None and ":" in rad:
            nyckel, varde = rad.split(":", 1)
            nyckel = nyckel.split(";")[0]
            if nyckel == "DTSTART":
                e["start"] = _tid(varde)
            elif nyckel == "DTEND":
                e["slut"] = _tid(varde)
            elif nyckel == "SUMMARY":
                e["amne"] = _amne(varde)
            elif nyckel == "LOCATION" and varde.strip():
                e["sal"] = varde.strip()
    return sorted(ut, key=lambda x: (str(x["start"])))


def _dag(e) -> date:
    return e["start"].date() if isinstance(e["start"], datetime) else e["start"]


def _rad(e) -> str:
    if not isinstance(e["start"], datetime):
        return f"heldag: {e.get('amne', '')}"
    s = f"{e['start']:%H:%M}–{e['slut']:%H:%M} {e.get('amne', '')}" if "slut" in e else f"{e['start']:%H:%M} {e.get('amne', '')}"
    return s + (f" ({e['sal']})" if e.get("sal") else "")


def dagar(nar: str, idag: date | None = None) -> list[date]:
    """'idag', 'imorgon', 'igår', 'måndag', 'veckan', 'nästa vecka', '2026-12-03' -> datum."""
    idag = idag or date.today()
    n = (nar or "idag").strip().lower()
    mandag = idag - timedelta(days=idag.weekday())
    if n in ("idag", "i dag", ""):
        return [idag]
    if n in ("imorgon", "i morgon"):
        return [idag + timedelta(days=1)]
    if n in ("igår", "i går"):
        return [idag - timedelta(days=1)]
    if "nästa vecka" in n:
        return [mandag + timedelta(days=7 + i) for i in range(5)]
    if "vecka" in n:
        return [mandag + timedelta(days=i) for i in range(5)]
    for i, d in enumerate(VECKODAGAR):
        if d in n:  # kommande sådan dag (idag om det är den dagen); "nästa måndag" en vecka senare
            dd = idag + timedelta(days=(i - idag.weekday()) % 7)
            return [dd + timedelta(days=7)] if "nästa" in n and dd - idag < timedelta(days=7) and dd != idag else [dd]
    try:
        return [date.fromisoformat(n[:10])]
    except ValueError:
        return [idag]


def schema(vem: str, nar: str = "idag", idag: date | None = None) -> dict:
    """{'ellie': {'tisdag 1 december': ['08:00–08:50 Svenska', ...]}} för en eller alla ('alla')."""
    alla = barn()
    if not alla:
        return {"fel": "inga scheman är inlagda"}
    vilka = alla if (vem or "alla").lower() in ("alla", "barnen", "") else [vem.lower()]
    ds = dagar(nar, idag)
    ut = {}
    for v in vilka:
        if v not in alla:
            ut[v] = f"inget schema för {v}"
            continue
        try:
            hs = handelser(v)
        except (OSError, ValueError) as ex:
            ut[v] = f"kunde inte hämta schemat ({ex})"
            continue
        if not hs:
            ut[v] = "Vklass-kalendern är tom, inga lektioner inlagda"
            continue
        per = {}
        for d in ds:
            dagens = []
            for e in (e for e in hs if _dag(e) == d):  # slå ihop "10:05–10:35 Svenska" + "10:35–10:55 Svenska"
                if (dagens and isinstance(e["start"], datetime) and "slut" in dagens[-1] and
                        dagens[-1].get("amne") == e.get("amne") and dagens[-1]["slut"] == e["start"]):
                    dagens[-1] = {**dagens[-1], "slut": e.get("slut", dagens[-1]["slut"])}
                else:
                    dagens.append(e)
            idag_ = idag or date.today()
            rel = {0: " (idag)", 1: " (imorgon)", -1: " (igår)"}.get((d - idag_).days, "")
            nyckel = f"{VECKODAGAR[d.weekday()]} {d.day}/{d.month}{rel}"
            lek = [e for e in dagens if isinstance(e["start"], datetime)]
            hel = [e.get("amne", "") for e in dagens if not isinstance(e["start"], datetime)]
            if not lek and not hel:
                per[nyckel] = "ingen skola"
                continue
            info = {}
            if lek:
                info["börjar"] = f"{lek[0]['start']:%H:%M}"
                info["slutar"] = f"{max(e.get('slut', e['start']) for e in lek):%H:%M}"
                info["lektioner i ordning"] = [_rad(e) for e in lek]
            if hel:
                info["att komma ihåg (hela dagen)"] = hel
            per[nyckel] = info
        ut[v] = per
    return ut
