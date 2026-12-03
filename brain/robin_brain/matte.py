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
            + ". Ge inte svaret direkt: led barnet dit med en fråga i taget.\n")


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
