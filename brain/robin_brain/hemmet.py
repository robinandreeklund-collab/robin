"""Tvillingen styr hemmet via Home Assistant (research/google-home.md).

Home Assistant körs lokalt (WSL, http://localhost:8123); token i brain/data/ha_token.txt (gitignorerad). Två vägar:
  1. enheter som finns i Home Assistant styrs direkt (light.turn_on ...), och svaret bygger på vad HA faktiskt
     säger efteråt (aldrig "nu är det släckt" om anropet misslyckades);
  2. annars, om integrationen Google Assistant SDK finns: textkommando till Google ("släck i köket"), som styr allt
     i Google Home med de namn Robin gett prylarna där.

Regler i koden (inte i prompten):
  - aldrig låsa upp eller stänga av ett larm via tvillingen;
  - barnen: bara lampor, musik/tv, fläktar, dammsugare och scener; inte lås, larm, värme, portar/persienner;
  - bekräftelse först för känsliga saker (låsa, värme, öppna port/persienn, larm på), se KANSLIGT.
"""
import difflib
import os
import json
import queue
import re
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from . import config

HA_URL = "http://localhost:8123"
TOKEN_FIL = config.DATA / "ha_token.txt"

STYRBARA = {"light", "switch", "fan", "cover", "climate", "media_player", "vacuum", "lock", "scene", "script",
            "input_boolean", "alarm_control_panel", "humidifier", "water_heater"}
BARN_OK = {"light", "media_player", "fan", "vacuum", "scene", "input_boolean"}
DOMAN_SV = {"light": "lampa", "switch": "kontakt", "fan": "fläkt", "cover": "persienn/port", "climate": "termostat",
            "media_player": "högtalare/tv", "vacuum": "dammsugare", "lock": "lås", "scene": "scen", "script": "skript",
            "input_boolean": "brytare", "alarm_control_panel": "larm"}
TILLSTAND_SV = {"on": "på", "off": "av", "locked": "låst", "unlocked": "olåst", "open": "öppen", "closed": "stängd",
                "playing": "spelar", "paused": "pausad", "idle": "vilar", "docked": "i laddstationen",
                "cleaning": "städar", "returning": "på väg hem", "heat": "värme", "cool": "kyla", "auto": "auto",
                "armed_away": "larmat", "armed_home": "skalskydd", "disarmed": "avlarmat", "unavailable": "inte nåbar"}
# handling -> (tjänst per domän); "varde" används för ljusstyrka (%), temperatur (°C) och volym (%)
HANDLINGAR = {
    "tand": {"light": "turn_on", "switch": "turn_on", "fan": "turn_on", "input_boolean": "turn_on",
             "media_player": "turn_on", "humidifier": "turn_on", "scene": "turn_on", "script": "turn_on"},
    "slack": {"light": "turn_off", "switch": "turn_off", "fan": "turn_off", "input_boolean": "turn_off",
              "media_player": "turn_off", "humidifier": "turn_off"},
    "vaxla": {"light": "toggle", "switch": "toggle", "fan": "toggle", "input_boolean": "toggle"},
    "las": {"lock": "lock"},
    "oppna": {"cover": "open_cover"},
    "stang": {"cover": "close_cover"},
    "starta": {"vacuum": "start", "media_player": "media_play", "script": "turn_on", "scene": "turn_on"},
    "stoppa": {"vacuum": "return_to_base", "media_player": "media_pause"},
    "temperatur": {"climate": "set_temperature", "water_heater": "set_temperature"},
    "ljusstyrka": {"light": "turn_on"},
    "volym": {"media_player": "volume_set"},
    "larma": {"alarm_control_panel": "alarm_arm_away"},
}
ALDRIG = {("lock", "unlock"), ("lock", "open"), ("alarm_control_panel", "alarm_disarm")}
KANSLIGT = {("lock", "lock"), ("cover", "open_cover"), ("alarm_control_panel", "alarm_arm_away"),
            ("climate", "set_temperature"), ("water_heater", "set_temperature")}
SYNONYM = {"tänd": "tand", "slå på": "tand", "på": "tand", "sätt på": "tand", "släck": "slack", "stäng av": "slack",
           "av": "slack", "slå av": "slack", "lås": "las", "öppna": "oppna", "stäng": "stang", "starta": "starta",
           "spela": "starta", "stoppa": "stoppa", "pausa": "stoppa", "skicka hem": "stoppa", "larma": "larma"}
UPPLAS = re.compile(r"lås\s*upp|låsa\s*upp|avlarma|stäng\s*av\s*larmet|unlock|disarm", re.I)


def _token() -> str | None:
    try:
        return TOKEN_FIL.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def tillganglig() -> bool:
    return _token() is not None


def _anrop(metod: str, vag: str, data: dict | None = None, timeout: float = 6):
    req = urllib.request.Request(HA_URL + vag, method=metod, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Authorization": f"Bearer {_token()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read()
        return json.loads(b) if b else None


def _norm(s: str) -> str:
    s = re.sub(r":\w+", "", unicodedata.normalize("NFC", s.lower()))  # "tv:n" -> "tv"
    return " ".join(re.sub(r"[^\wåäö ]+", " ", s).split())


_CACHE = {"t": 0.0, "v": []}


def enheter(max_alder: float = 10) -> list[dict]:
    """Styrbara enheter i Home Assistant: entity_id, namn, domän, tillstånd (kort cache)."""
    if time.time() - _CACHE["t"] < max_alder:
        return _CACHE["v"]
    out = []
    for s in _anrop("GET", "/api/states") or []:
        dom = s["entity_id"].split(".")[0]
        if dom not in STYRBARA:
            continue
        a = s.get("attributes", {})
        out.append({"id": s["entity_id"], "namn": a.get("friendly_name", s["entity_id"]), "doman": dom,
                    "tillstand": s["state"], "attr": a})
    _CACHE.update(t=time.time(), v=out)
    return out


TYP_ORD = [(r"lamp|ljus|belysning", {"light", "switch"}), (r"dörr|lås", {"lock"}), (r"dammsug|robot", {"vacuum"}),
           (r"värme|termostat|grader|element", {"climate", "water_heater"}), (r"persienn|rullgardin|fönster|port|garage",
           {"cover"}), (r"musik|högtalare|tv|radio", {"media_player"}), (r"fläkt", {"fan"}), (r"larm", {"alarm_control_panel"})]
HANDLING_TYP = {"las": {"lock"}, "temperatur": {"climate", "water_heater"}, "oppna": {"cover"}, "stang": {"cover"},
                "volym": {"media_player"}, "ljusstyrka": {"light"}, "larma": {"alarm_control_panel"}}
FYLLORD = r"\b(lampan|lampa|lamporna|lampor|ljuset|ljusen|i|på|den|det|vid|alla|allt|hela|rummet|en|ett)\b"


def _hitta(namn: str, handling: str = "") -> dict | None:
    """'köket', 'lampan i hallen', 'taklampan' -> bästa enheten, eller None. Typen (lampa, lås, dammsugare ...) läses
    ur orden och handlingen och begränsar sökningen; sedan ord- och teckenlikhet mot namnet."""
    q0 = _norm(namn)
    typer = set().union(*[t for p, t in TYP_ORD if re.search(p, q0)] or [set()]) or HANDLING_TYP.get(handling, set())
    q = re.sub(FYLLORD, " ", q0).strip() or q0
    best, score = None, 0.0
    for e in enheter():
        if typer and e["doman"] not in typer:
            continue
        n = _norm(e["namn"])
        ord_ = len(set(q.split()) & set(n.split())) / max(1, len(q.split()))
        s = max(difflib.SequenceMatcher(None, q, n).ratio(), difflib.SequenceMatcher(None, q0, n).ratio()) + 0.5 * ord_
        if q and (q in n or n in q):
            s += 0.4
        elif q and len(os.path.commonprefix([q, n])) >= 5:  # "värmen" ~ "värmepumpen"
            s += 0.3
        if s > score:
            best, score = e, s
    return best if score >= 0.75 else None


def _beskriv(e: dict) -> str:
    t = TILLSTAND_SV.get(e["tillstand"], e["tillstand"])
    a = e["attr"]
    extra = ""
    if e["doman"] == "light" and e["tillstand"] == "on" and a.get("brightness"):
        extra = f" ({round(a['brightness'] / 2.55)} %)"
    if e["doman"] == "climate":
        cur, mal = a.get("current_temperature"), a.get("temperature")
        extra = f" (nu {cur} °C, inställd {mal} °C)" if cur is not None else ""
    return f"{e['namn']}: {t}{extra}"


def status(fraga: str = "", lyssnare: str = "robin") -> dict:
    """Läget i hemmet; med fraga ('köket', 'lås', 'värme') bara det som matchar, annars en sammanfattning."""
    if not tillganglig():
        return {"fel": "hemmet är inte kopplat (ingen Home Assistant-token)"}
    try:
        es = enheter(0)
    except (urllib.error.URLError, OSError) as e:
        return {"fel": f"Home Assistant svarar inte ({e})"}
    q = _norm(fraga or "")
    if q:
        dom = next((d for d, sv in DOMAN_SV.items() if sv.split("/")[0] in q or d in q), None)
        hit = [e for e in es if (dom and e["doman"] == dom) or any(w in _norm(e["namn"]) for w in q.split() if len(w) > 2)]
        es = hit or es
    pa = [e for e in es if e["tillstand"] in ("on", "playing", "cleaning", "unlocked", "open")]
    return {"enheter": [_beskriv(e) for e in es[:25]], "pa_eller_oppet": [e["namn"] for e in pa][:15]}


def planera(enhet: str, handling: str, varde: float | None, lyssnare: str, is_owner: bool) -> dict:
    """Steg 1: tolka och kontrollera (utan att göra något). Ger {'utfor': ...} eller {'fraga': ...} eller {'svar': ...}."""
    h = SYNONYM.get(_norm(handling), _norm(handling).replace("ä", "a").replace("å", "a").replace("ö", "o"))
    if UPPLAS.search(f"{handling} {enhet}"):
        return {"svar": "Det kan jag inte göra, att låsa upp eller stänga av larmet får en vuxen göra själv."}
    if not tillganglig():
        return {"svar": "Hemmet är inte kopplat än, så det kan jag inte styra."}
    try:
        e = _hitta(enhet, h)
    except (urllib.error.URLError, OSError):
        return {"svar": "Jag når inte hemmet just nu."}
    if e is None:
        if google_kan():
            return _google_plan(enhet, h, varde, is_owner)
        return {"svar": f"Jag hittar inget som heter {enhet} här hemma."}
    if e["doman"] in ("lock", "alarm_control_panel") and h in ("oppna", "slack", "stoppa", "vaxla"):
        # "öppna/stäng av" ett lås eller larm = låsa upp/avlarma: aldrig via tvillingen
        return {"svar": "Det kan jag inte göra, att låsa upp eller stänga av larmet får en vuxen göra själv."}
    tj = HANDLINGAR.get(h, {}).get(e["doman"])
    if tj is None:
        verb = {"tand": "tända", "slack": "släcka", "vaxla": "slå om", "las": "låsa", "oppna": "öppna",
                "stang": "stänga", "starta": "starta", "stoppa": "stoppa", "temperatur": "ställa temperaturen på",
                "ljusstyrka": "dimra", "volym": "ändra volymen på", "larma": "larma"}.get(h, handling)
        return {"svar": f"{e['namn']} kan jag inte {verb}."}
    if (e["doman"], tj) in ALDRIG:
        return {"svar": "Det kan jag inte göra, att låsa upp eller stänga av larmet får en vuxen göra själv."}
    if not is_owner and e["doman"] not in BARN_OK:
        return {"svar": f"{e['namn']} får bara en vuxen styra."}
    data = {"entity_id": e["id"]}
    if h == "ljusstyrka" and varde is not None:
        data["brightness_pct"] = max(1, min(100, int(varde)))
    elif h == "temperatur" and varde is not None:
        data["temperature"] = float(varde)
    elif h == "volym" and varde is not None:
        data["volume_level"] = max(0.0, min(1.0, float(varde) / 100))
    plan = {"doman": e["doman"], "tjanst": tj, "data": data, "namn": e["namn"], "h": h, "varde": varde}
    if (e["doman"], tj) in KANSLIGT:
        vad = {"las": f"låsa {e['namn']}", "oppna": f"öppna {e['namn']}", "larma": f"slå på {e['namn']}",
               "temperatur": f"ställa {e['namn']} på {varde} grader"}.get(h, f"{handling} {e['namn']}")
        return {"fraga": f"Ska jag {vad}?", "utfor": plan}
    return {"utfor": plan}


# Googles kommando-API (Google Assistant SDK) stöder inte svenska: kommandot skrivs på engelska med prylens namn som
# Robin gett den i Google Home (svenska namn fungerar i en engelsk mening, t.ex. "turn off Köket").
GOOGLE_EN = {"tand": "turn on {x}", "slack": "turn off {x}", "vaxla": "toggle {x}", "las": "lock {x}",
             "oppna": "open {x}", "stang": "close {x}", "starta": "start {x}", "stoppa": "stop {x}",
             "temperatur": "set {x} to {v} degrees", "ljusstyrka": "set {x} to {v} percent",
             "volym": "set the volume of {x} to {v} percent"}


# Rum heter oftast grundform i Google Home ("Kontor", "Kök"); i tal säger man "kontoret", "köket". Utan grundform tar
# Google närmaste enhetsnamn ("kontoret" -> "Kontor tv"), så rummen skrivs om, och "tänd i kontoret" blir rummets lampor.
RUM = ["vardagsrum", "sovrum", "badrum", "barnrum", "gästrum", "arbetsrum", "lekrum", "allrum", "tvrum", "kontor", "kök",
       "hall", "tvättstuga", "matsal", "entré", "garage", "altan", "veranda", "trädgård", "uteplats", "balkong", "källare",
       "vind", "trappa", "toalett", "bastu", "förråd", "rum"]
RUM_SLUT = ("", "et", "en", "n", "t", "met", "net", "an")


def _grund(ord_: str) -> str | None:
    """'kontoret' -> 'kontor', 'sovrummet' -> 'sovrum', 'tvättstugan' -> 'tvättstuga'; None om det inte är ett rum."""
    for r in RUM:
        if ord_.startswith(r) and ord_[len(r):] in RUM_SLUT:
            return r
    return None


def _google_namn(enhet: str, h: str, typer: set) -> str:
    namn = re.sub(FYLLORD, " ", _norm(enhet)).strip() or _norm(enhet)
    ord_ = namn.split()
    grund = [_grund(w) for w in ord_]
    if any(grund):
        rum = " ".join(g for g in grund if g)
        if all(grund) and h in ("tand", "slack", "vaxla", "ljusstyrka") and typer <= {"light", "switch"}:
            return f"the lights in {rum}"
        if any(g and g != w for g, w in zip(grund, ord_)):  # "tv:n i kontoret" -> "tv in kontor"; "kontor tv" orörd
            return f"{' '.join(w for g, w in zip(grund, ord_) if not g)} in {rum}"
    return namn


def _google_plan(enhet: str, h: str, varde, is_owner: bool) -> dict:
    """Samma regler som för Home Assistant-enheter, fast typen bara kan gissas ur namnet."""
    typer = set().union(*[t for p, t in TYP_ORD if re.search(p, _norm(enhet))] or [set()]) | HANDLING_TYP.get(h, set())
    namn = " ".join(re.sub(FYLLORD, " ", _norm(enhet)).split()) or enhet  # så som det sägs (i svaren)
    if typer & {"lock", "alarm_control_panel"} and h in ("oppna", "slack", "stoppa", "vaxla"):
        return {"svar": "Det kan jag inte göra, att låsa upp eller stänga av larmet får en vuxen göra själv."}
    if not is_owner and typer - BARN_OK:
        return {"svar": f"{enhet.capitalize()} får bara en vuxen styra."}
    mall = GOOGLE_EN.get(h)
    if mall is None or ("{v}" in mall and varde is None):
        return {"svar": f"Det vet jag inte hur jag ska säga till Google."}
    kommando = mall.format(x=_google_namn(enhet, h, typer), v=int(varde) if varde is not None else "")
    plan = {"google": kommando, "namn": namn, "h": h, "varde": varde}
    if typer & {"lock", "alarm_control_panel", "climate", "cover"} or h in ("las", "larma", "temperatur", "oppna"):
        vad = {"las": f"låsa {namn}", "oppna": f"öppna {namn}", "temperatur": f"ställa {namn} på {varde} grader",
               "larma": f"slå på {namn}"}.get(h, f"göra det med {namn}")
        return {"fraga": f"Ska jag {vad}?", "utfor": plan}
    return {"utfor": plan}


def utfor(plan: dict) -> str:
    """Steg 2: gör det, läs tillståndet efteråt och svara utifrån verkligheten."""
    try:
        if "google" in plan:
            text = google_fraga(plan["google"])
            if text is None:  # tolken når inte Google: HA-tjänsten (bara ljud, inget kvitto)
                _anrop("POST", "/api/services/google_assistant_sdk/send_text_command", {"command": plan["google"]}, 15)
                return f"Okej, jag har bett Google om det ({plan['namn']})."
            return google_svar(text, plan)
        andrade = _anrop("POST", f"/api/services/{plan['doman']}/{plan['tjanst']}", plan["data"], 10)
    except (urllib.error.URLError, OSError) as ex:
        return f"Det gick inte, hemmet svarade inte ({getattr(ex, 'code', '') or 'fel'})."
    _CACHE["t"] = 0  # tillstånden har ändrats
    eid = plan["data"]["entity_id"]
    # HA svarar med de tillstånd som ändrades under anropet; finns enheten där behövs ingen väntan
    s = next((x for x in andrade or [] if isinstance(x, dict) and x.get("entity_id") == eid), None)
    try:
        if s is None:
            time.sleep(0.4)
            s = _anrop("GET", f"/api/states/{eid}")
        e = {"namn": plan["namn"], "doman": plan["doman"], "tillstand": s["state"], "attr": s.get("attributes", {})}
        return f"Klart. {_beskriv(e)}."
    except (urllib.error.URLError, OSError, KeyError):
        return "Klart, tror jag, men jag kunde inte kontrollera det."


# --- Googles svar som text (google_tolk.py i Home Assistants venv i WSL, en långlivad process) ---
WSL_DISTRO = "Ubuntu-24.04"
HA_PYTHON = "/srv/hass/venv/bin/python"
_TOLK = {"p": None, "q": None}
_TOLK_LAS = threading.Lock()


def _wsl_vag(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def _tolk():
    p = _TOLK["p"]
    if p is None or p.poll() is not None:
        p = subprocess.Popen(["wsl.exe", "-d", WSL_DISTRO, "-u", "root", "--", HA_PYTHON, "-I",
                              _wsl_vag(Path(__file__).with_name("google_tolk.py"))],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        q = queue.Queue()
        threading.Thread(target=lambda: [q.put(r) for r in p.stdout], daemon=True).start()
        _TOLK.update(p=p, q=q)
    return _TOLK["p"], _TOLK["q"]


def google_fraga(kommando: str, timeout: float = 20) -> str | None:
    """Kommandot till Google; Googles svar som (engelsk) text, '' om Google inte sa något, None om tolken inte svarar."""
    with _TOLK_LAS:
        try:
            p, q = _tolk()
            while not q.empty():
                q.get_nowait()
            p.stdin.write(json.dumps({"kommando": kommando}) + "\n")
            p.stdin.flush()
            svar = json.loads(q.get(timeout=timeout))
        except (OSError, ValueError, queue.Empty):
            if _TOLK["p"] is not None:
                _TOLK["p"].kill()
            _TOLK["p"] = None
            return None
    return None if "fel" in svar else svar.get("text", "")


TAL_EN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def google_svar(text: str, plan: dict) -> str:
    """Googles engelska svar -> en kort svensk replik som bygger på vad Google faktiskt sa."""
    t, namn, h = text.lower(), plan["namn"], plan.get("h")
    m = re.search(r"\b(\d+|" + "|".join(TAL_EN) + r") (lights?|devices?)\b", t)
    antal = (int(m.group(1)) if m.group(1).isdigit() else TAL_EN[m.group(1)]) if m else None
    saker = (f"{antal} lampor" if antal and antal > 1 else "lampan") if m and m.group(2).startswith("light") else (
        f"{antal} enheter" if antal and antal > 1 else namn)
    if not t:
        return f"Jag har bett Google om det ({namn}), men fick inget svar tillbaka."
    if re.search(r"offline|not available|aren't available|isn't available|unavailable|unreachable|not responding|"
                 r"isn't responding|aren't responding|couldn't reach|can't reach", t):
        var = f" i {namn}" if saker != namn else ""
        return f"Det gick inte. Google säger att {saker}{var} är offline, så {'de' if antal and antal > 1 else 'den'} svarar inte."
    if re.search(r"sorry|don't understand|didn't understand|not sure|couldn't find|can't find|no device|"
                 r"haven't set up|don't have|doesn't seem", t):
        return f"Google hittade inget som heter {namn}, eller förstod inte. Vad heter det i Google Home-appen?"
    vad = re.search(r"turning (?:on |off )?(?:the )?(.+?)(?: on| off)?[.!]?$", t)
    vad = vad.group(1).strip() if vad else None
    vad = None if vad and re.fullmatch(r"(\d+|" + "|".join(TAL_EN) + r") (lights?|devices?)", vad) else vad
    if re.search(r"\b(turning|turned)\b", t):
        pa = re.search(r"\bon\b", t) and not re.search(r"\boff\b", t)
        av = re.search(r"\boff\b", t) and not re.search(r"\bon\b", t)
        pa = pa or (not av and h == "tand")
        verb = "tände" if pa else "släckte" if (av or h == "slack") else "ändrade"
        return f"Klart, jag {verb} {saker if m else (vad or namn)}{f' i {namn}' if m and antal else ''}."
    p = re.search(r"(\d+) ?(%|percent)", t)
    if p:
        return f"Klart, {namn} är på {p.group(1)} procent."
    g = re.search(r"(\d+(?:\.\d+)?) ?(°|degrees)", t)
    if g:
        return f"Klart, {namn} är inställd på {g.group(1)} grader."
    if re.search(r"\block(ing|ed)\b", t):
        return f"Klart, {namn} är låst."
    if re.search(r"\b(starting|started|okay|ok|alright|sure|got it|done)\b", t):
        return f"Klart, Google har gjort det ({namn})."
    return f"Google svarade på engelska: {text}"


def google_kan() -> bool:
    try:
        return any(s.get("domain") == "google_assistant_sdk" for s in (_anrop("GET", "/api/services") or []))
    except (urllib.error.URLError, OSError):
        return False
