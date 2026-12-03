"""Facit för mattehjälpen: talen i barnets fråga räknas ut i kod, så att tvillingen (9B räknar ibland fel) aldrig
säger att ett fel svar är rätt. "Vad är sju gånger åtta?", "45 + 38", "hundra minus tjugofem", "56 delat med 7".

facit(text) -> en rad till <bakgrund>, eller "" om inget tal hittas. kontroll(text, forra_tal) -> om barnet bara säger
ett tal ("femtiosex") efter ett tal i förra repliken: rätt eller fel enligt facit.
"""
import re
from fractions import Fraction

ENHET = {"noll": 0, "en": 1, "ett": 1, "två": 2, "tre": 3, "fyra": 4, "fem": 5, "sex": 6, "sju": 7, "åtta": 8, "nio": 9,
         "tio": 10, "elva": 11, "tolv": 12, "tretton": 13, "fjorton": 14, "femton": 15, "sexton": 16, "sjutton": 17,
         "arton": 18, "nitton": 19}
TIOTAL = {"tjugo": 20, "trettio": 30, "fyrtio": 40, "femtio": 50, "sextio": 60, "sjuttio": 70, "åttio": 80, "nittio": 90}
OP = {"plus": "+", "minus": "-", "gånger": "*", "x": "*", "×": "*", "*": "*", "·": "*", "delat med": "/", "delat på": "/",
      "genom": "/", "/": "/", ":": "/", "+": "+", "-": "-", "−": "-"}


def _ord_tal(w: str) -> int | None:
    """Ett talord upp till 9999: "tjugofem", "hundratjugotre", "tvåtusenfemhundra"."""
    w = w.lower().replace("-", "")
    # talade former och vanliga hörfel ("Femteosex" i demon 2026-12-03): femti/femte -> femtio osv.
    for fel, ratt in ((r"tjug[eio]", "tjugo"), (r"tr[eä]tti?o?", "trettio"), (r"f[yö]rti?o?", "fyrtio"),
                      (r"femt[ie]o?", "femtio"), (r"sextio?", "sextio"), (r"sjuttio?", "sjuttio"),
                      (r"åttio?", "åttio"), (r"nittio?", "nittio")):
        w = re.sub(fel, ratt, w)
    if not w:
        return None
    if w.isdigit():
        return int(w)
    tot, rest = 0, w
    for stor, varde in (("tusen", 1000), ("hundra", 100)):
        if stor in rest:
            fore, rest = rest.split(stor, 1)
            n = 1 if fore in ("", "en", "ett") else _ord_tal(fore)
            if n is None:
                return None
            tot += n * varde
    if not rest:
        return tot
    for t, v in TIOTAL.items():
        if rest.startswith(t):
            e = rest[len(t):]
            if not e:
                return tot + v
            if e in ENHET and ENHET[e] < 10:
                return tot + v + ENHET[e]
            return None
    return tot + ENHET[rest] if rest in ENHET else None


TAL = r"(\d+(?:[.,]\d+)?|[a-zåäö]+)"
UTTRYCK = re.compile(TAL + r"\s*(plus|minus|gånger|delat med|delat på|genom|[x×*·/:+\-−])\s*" + TAL, re.I)


def _tal(s: str):
    s = s.replace(",", ".")
    if re.fullmatch(r"\d+\.\d+", s):
        return Fraction(s)
    v = _ord_tal(s)
    return Fraction(v) if v is not None else None


def _visa(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    hel, rest = divmod(x.numerator, x.denominator)
    dec = f"{float(x):.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{dec} ({hel} rest {rest})" if hel else dec


def rakna(text: str) -> list[str]:
    ut = []
    for a, op, b in UTTRYCK.findall(text.lower()):
        x, y, o = _tal(a), _tal(b), OP.get(op.lower())
        if x is None or y is None or o is None:
            continue
        if o == "/" and y == 0:
            continue
        r = {"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else None}[o]
        ut.append(f"{_visa(x)} {dict(zip('+-*/', '+−·:'))[o]} {_visa(y)} = {_visa(r)}")
    return ut


def facit(text: str) -> str:
    rader = rakna(text)
    if not rader:
        return ""
    return ("Facit (uträknat i kod, lita bara på detta och säg aldrig att ett annat svar är rätt): " + "; ".join(rader)
            + ". Ge inte svaret direkt: led barnet dit med en fråga i taget. Högst två korta meningar.\n")


def kontroll(text: str, forra: str) -> str:
    """Barnet svarar med ett tal ("femtiosex", "56") efter att tvillingen ställt ett tal: rätt eller fel."""
    # sista talet i repliken, vad som än står runt ("Ehm, 56?" gav förut inget tal, och 9B sa "nästan" om rätt svar)
    svar = None
    for w in reversed(re.findall(r"\d+(?:[.,]\d+)?|[a-zåäö]+", text.lower())):
        if w in ("en", "ett") and len(text.split()) > 1:
            continue
        if (v := _tal(w)) is not None:
            svar = v
            break
    if len(re.findall(r"[a-zåäö]+", text.lower())) > 8:  # en lång mening är inget svar
        return ""
    tal = rakna(forra)
    if svar is None or not tal:
        return ""
    ratt = tal[-1].split("= ")[1].split(" ")[0].replace(",", ".")
    if Fraction(ratt) == svar:
        return f"Facit: barnets svar {_visa(svar)} är RÄTT ({tal[-1]}). Beröm, fråga gärna hur hen tänkte.\n"
    return (f"Facit: barnets svar {_visa(svar)} är FEL, rätt är {tal[-1].split('= ')[1]} ({tal[-1]}). Säg snällt att det "
            "inte riktigt stämmer och hjälp med ett mindre steg, ge inte svaret direkt.\n")


# ---- begrepp: ett exempel på whiteboarden när barnet frågar vad något är ----
# 9B anropade verktyget tavla i bara ett av fyra fall (och sa "med hjälp av mitt verktyg"), så vanliga begrepp ritas
# här i kod; tvillingen får veta vad tavlan visar och förklarar utifrån det.
BRAK_ORD = {"halv": 2, "halva": 2, "halvor": 2, "hälften": 2, "tredjedel": 3, "tredjedelar": 3, "fjärdedel": 4,
            "fjärdedelar": 4, "femtedel": 5, "femtedelar": 5, "sjättedel": 6, "sjättedelar": 6, "åttondel": 8,
            "åttondelar": 8, "tiondel": 10, "tiondelar": 10}
TIMME = {"ett": 1, "en": 1, "två": 2, "tre": 3, "fyra": 4, "fem": 5, "sex": 6, "sju": 7, "åtta": 8, "nio": 9, "tio": 10,
         "elva": 11, "tolv": 12}


def _timme(w: str) -> int | None:
    return int(w) if w.isdigit() else TIMME.get(w)


def klocktid(text: str) -> str | None:
    """'kvart över två' -> '2:15', 'halv tre' -> '2:30', 'kvart i fyra' -> '3:45', 'fem över sju', 'klockan 14.30'."""
    t = text.lower()
    if m := re.search(r"\b(\d{1,2})[:.](\d{2})\b", t):
        return f"{int(m.group(1))}:{m.group(2)}"
    if m := re.search(r"\bkvart\s+(över|i)\s+(\w+)", t):
        if (h := _timme(m.group(2))):
            return f"{h}:15" if m.group(1) == "över" else f"{(h - 1) or 12}:45"
    if m := re.search(r"\b(fem|tio|tjugo)\s+(över|i)\s+(halv\s+)?(\w+)", t):
        mi, h = {"fem": 5, "tio": 10, "tjugo": 20}[m.group(1)], _timme(m.group(4))
        if h:
            if m.group(3):  # fem i halv tre = 2:25, fem över halv tre = 2:35
                return f"{(h - 1) or 12}:{30 + mi if m.group(2) == 'över' else 30 - mi:02d}"
            return f"{h}:{mi:02d}" if m.group(2) == "över" else f"{(h - 1) or 12}:{60 - mi:02d}"
    if m := re.search(r"\bhalv\s+(\w+)", t):  # efter "fem i halv tre", som annars blev 2:30
        if (h := _timme(m.group(1))):
            return f"{(h - 1) or 12}:30"
    if m := re.search(r"\bklockan\s+(\w+)\b", t):
        if (h := _timme(m.group(1))):
            return f"{h}:00"
    return None


def tavla_for(text: str) -> dict | None:
    """Ett exempel att rita när repliken handlar om ett begrepp (och inte innehåller ett tal att räkna)."""
    t = text.lower()
    if re.search(r"\bklocka|klockan|kvart (över|i)|halv \w+|vad är klockan", t):
        tid = klocktid(t)
        if tid or re.search(r"klocka", t):
            return {"typ": "klocka", "tid": tid or "3:00", "rubrik": "Klockan " + (tid or "3:00").replace(":", ".")}
    if re.search(r"\bbråk|fjärdedel|tredjedel|femtedel|åttondel|tiondel|hälften|halvor\b", t):
        n = next((v for w, v in BRAK_ORD.items() if re.search(rf"\b{w}\b", t)), 4)
        tal = next((v for w, v in ENHET.items() if 0 < v <= 12 and re.search(rf"\b{w}\s+\w*del", t)), None)
        taljare = tal if tal and tal <= n * 2 else max(1, n - 1)
        return {"typ": "brak", "taljare": taljare, "namnare": n, "rubrik": f"{taljare}/{n}"}
    if re.search(r"\bprocent|%", t):
        m = re.search(r"(\d{1,3})\s*(procent|%)", t)
        v = int(m.group(1)) if m and int(m.group(1)) <= 100 else 25
        return {"typ": "procent", "varde": v, "rader": [f"{v} procent = {v} av 100"]}
    if re.search(r"\bomkrets|area\b|\byta\b", t):
        return {"typ": "form", "form": "rektangel", "bredd": 6, "hojd": 4, "rubrik": "Omkrets och area"}
    for form in ("kvadrat", "rektangel", "triangel", "cirkel"):
        if re.search(rf"\b{form}", t):
            return {"typ": "form", "form": form, "bredd": 6 if form != "kvadrat" else 4, "hojd": 4, "rubrik": form.capitalize()}
    if re.search(r"tallinje", t):
        return {"typ": "tallinje", "fran": 0, "till": 20, "markera": [5, 12], "rubrik": "Tallinjen"}
    if re.search(r"\b(vad är|hur funkar|hur fungerar|förklara)\b.*\b(gånger|multiplikation)", t):
        return {"typ": "uttryck", "a": 3, "op": "*", "b": 4}
    if re.search(r"\b(vad är|hur funkar|hur fungerar|förklara)\b.*\b(delat|division|dela)", t):
        return {"typ": "uttryck", "a": 12, "op": "/", "b": 3}
    return None


def beskriv(d: dict) -> str:
    typ = d.get("typ")
    if typ == "klocka":
        # 9B sa "korta visaren pekar nästan på tre" vid 2.15: säg var visarna faktiskt står
        h, mi = (int(x) for x in d["tid"].split(":"))
        lang = {0: "på 12", 15: "på 3", 30: "på 6", 45: "på 9"}.get(mi, f"på {mi // 5 or 12}:an ({mi} minuter)")
        kort = f"på {h}" if mi < 10 else f"mitt emellan {h} och {h % 12 + 1}" if 20 <= mi <= 40 else (
            f"strax efter {h}" if mi < 30 else f"nästan på {h % 12 + 1}")
        # ...och klockslaget i ord: i videon sa 9B "det betyder alltså halv tre" om 2.15
        nasta = {1: "ett", 2: "två", 3: "tre", 4: "fyra", 5: "fem", 6: "sex", 7: "sju", 8: "åtta", 9: "nio", 10: "tio",
                 11: "elva", 12: "tolv"}
        ord_ = {0: f"klockan {nasta[h]}", 15: f"kvart över {nasta[h]}", 30: f"halv {nasta[h % 12 + 1]}",
                45: f"kvart i {nasta[h % 12 + 1]}"}.get(mi, f"{d['tid'].replace(':', '.')}")
        return (f"en klocka som visar {d['tid'].replace(':', '.')}, det vill säga {ord_} (säg exakt så, inget annat "
                f"klockslag): korta visaren (timmar) står {kort}, långa visaren (minuter) står {lang}")
    if typ == "brak":
        return f"en cirkel delad i {d['namnare']} lika stora bitar där {d['taljare']} är ifyllda ({d['taljare']}/{d['namnare']})"
    if typ == "procent":
        return f"ett rutnät med 100 rutor där {d['varde']} är ifyllda ({d['varde']} procent)"
    if typ == "form":
        return f"en {d['form']} {d.get('bredd')} gånger {d.get('hojd')} med omkrets och area uträknade"
    if typ == "tallinje":
        return f"en tallinje från {d['fran']} till {d['till']} med {', '.join(map(str, d['markera']))} markerade"
    if typ == "uttryck":
        return f"{d['a']} {'gånger' if d['op'] == '*' else 'delat med'} {d['b']} ritat som prickar"
    return "ett exempel"
