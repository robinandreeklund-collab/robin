"""Tid och datum för tvillingen: vad det är för dag, vecka och tid på dygnet, vad som händer snart (svenska högtider,
familjens födelsedagar ur minnet) och relativa tider ("i förrgår", "för tre veckor sedan") till minnen och samtal.

Språkmodellen räknar dåligt med datum, så allt räknas ut här och står färdigt i <bakgrund>.
"""
import re
from datetime import date, datetime, timedelta

VECKODAGAR = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]
MANADER = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti",
           "september", "oktober", "november", "december"]


def datum_text(d: date, ar: bool = False) -> str:
    return f"{VECKODAGAR[d.weekday()]} {d.day} {MANADER[d.month - 1]}" + (f" {d.year}" if ar else "")


def dygn(h: int) -> str:
    return ("natt" if h < 5 else "tidig morgon" if h < 7 else "morgon" if h < 10 else "förmiddag" if h < 12
            else "lunchtid" if h < 13 else "eftermiddag" if h < 17 else "kväll" if h < 22 else "sen kväll")


def _pask(y: int) -> date:  # gregoriansk påskdag (Meeus/Jones/Butcher)
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    return date(y, month, (h + l - 7 * m + 114) % 31 + 1)


def _forsta(y, mon, wd, start=1):  # första veckodagen wd (0 = måndag) från ett datum
    d = date(y, mon, start)
    return d + timedelta((wd - d.weekday()) % 7)


def hogtider(y: int) -> list[tuple[date, str]]:
    p = _pask(y)
    jul = date(y, 12, 25)
    advent1 = jul - timedelta(days=(jul.weekday() + 1) % 7 or 7) - timedelta(weeks=3)  # fjärde söndagen före juldagen
    out = [(date(y, 1, 1), "nyårsdagen"), (date(y, 1, 6), "trettondedag jul"),
           (date(y, 2, 14), "alla hjärtans dag"), (p - timedelta(47), "fettisdagen"),
           (p - timedelta(3), "skärtorsdagen"), (p - timedelta(2), "långfredagen"), (p - timedelta(1), "påskafton"),
           (p, "påskdagen"), (p + timedelta(1), "annandag påsk"), (date(y, 4, 30), "valborg"),
           (date(y, 5, 1), "första maj"), (_forsta(y, 5, 6, 25), "mors dag"), (p + timedelta(39), "Kristi himmelfärd"),
           (date(y, 6, 6), "nationaldagen"), (_forsta(y, 6, 4, 19), "midsommarafton"),
           (_forsta(y, 10, 5, 31), "alla helgons dag"),  # lördagen 31 okt-6 nov
           (date(y, 10, 31), "halloween"), (_forsta(y, 11, 6, 8), "fars dag"),
           (advent1, "första advent"), (advent1 + timedelta(7), "andra advent"),
           (advent1 + timedelta(14), "tredje advent"), (advent1 + timedelta(21), "fjärde advent"),
           (date(y, 12, 13), "lucia"), (date(y, 12, 24), "julafton"), (date(y, 12, 25), "juldagen"),
           (date(y, 12, 26), "annandag jul"), (date(y, 12, 31), "nyårsafton")]
    return sorted(out)


def om_dagar(n: int) -> str:
    return ("idag" if n == 0 else "imorgon" if n == 1 else "i övermorgon" if n == 2 else f"om {n} dagar"
            if n < 60 else f"om ungefär {round(n / 30)} månader")


def relativ(iso: str, nu: datetime | None = None) -> str:
    """'idag kl. 14', 'igår kväll', 'i förrgår', 'i fredags', 'för tre veckor sedan' ..."""
    nu = nu or datetime.now()
    try:
        t = datetime.fromisoformat(iso[:19])
    except ValueError:
        return iso
    d = (nu.date() - t.date()).days
    if d <= 0:
        mins = (nu - t).total_seconds() / 60
        return "nyss" if mins < 15 else f"för {round(mins)} minuter sedan" if mins < 60 else f"idag {dygn(t.hour)} (kl. {t:%H})"
    if d == 1:
        return f"igår {dygn(t.hour)}"
    if d == 2:
        return "i förrgår"
    if d < 7:
        return f"i {VECKODAGAR[t.weekday()]}s"
    if d < 14:
        return "förra veckan"
    if d < 60:
        return f"för {round(d / 7)} veckor sedan"
    if d < 365:
        return f"för {round(d / 30)} månader sedan"
    return f"för {round(d / 365)} år sedan" if d >= 548 else "för ett år sedan"



# --- tidpunkter som användaren säger dem ("på lördag kl. tio", "tisdag 14.20", "om en timme") -> datum/tid
_TAL = {"en": 1, "ett": 1, "två": 2, "tre": 3, "fyra": 4, "fem": 5, "sex": 6, "sju": 7, "åtta": 8, "nio": 9, "tio": 10,
        "elva": 11, "tolv": 12, "tretton": 13, "fjorton": 14, "femton": 15, "sexton": 16, "sjutton": 17, "arton": 18,
        "nitton": 19, "tjugo": 20, "tjugoen": 21, "tjugotvå": 22, "tjugotre": 23, "trettio": 30, "fyrtiofem": 45}
_TALORD = "|".join(sorted(_TAL, key=len, reverse=True))


def _tal(x: str) -> int | None:
    return int(x) if x.isdigit() else _TAL.get(x)


def tolka_tid(text: str, nu: datetime | None = None) -> tuple[date | None, tuple[int, int] | None, datetime | None]:
    """Det datum och klockslag som står i en svensk mening, räknat i kod (modellen räknade fel på veckodagar:
    "på lördag" blev söndag). -> (datum, (timme, minut), exakt tidpunkt för "om en timme"/"om 20 minuter")."""
    nu = nu or datetime.now()
    t = text.lower()
    m = re.search(rf"\bom\s+(\d+|{_TALORD}|en halv)\s*(minut|minuter|min|timme|timmar|h)\b", t) or \
        re.search(r"\bom\s+(en\s+)?(halvtimme|kvart)\b", t)
    if m:
        if m.group(2) in ("halvtimme", "kvart"):
            delta = timedelta(minutes=30 if m.group(2) == "halvtimme" else 15)
        else:
            n = 0.5 if m.group(1) == "en halv" else (_tal(m.group(1)) or 0)
            delta = timedelta(minutes=n) if m.group(2).startswith("m") else timedelta(hours=n)
        x = nu + delta
        return x.date(), (x.hour, x.minute), x
    d = None
    idag = nu.date()
    if re.search(r"\bi\s*övermorgon\b", t):
        d = idag + timedelta(2)
    elif re.search(r"\bimorgon\b|\bi morgon\b", t):
        d = idag + timedelta(1)
    elif re.search(r"\bidag\b|\bi kväll\b|\bikväll\b|\bi eftermiddag\b", t):
        d = idag
    if d is None and (m := _DATUM.search(t)):
        dag, man = int(m.group(1)), MANADER.index(m.group(2)) + 1
        ar = int(m.group(3)) if m.group(3) else idag.year
        try:
            d = date(ar, man, dag)
            if not m.group(3) and d < idag:
                d = date(ar + 1, man, dag)
        except ValueError:
            d = None
    if d is None and (m := re.search(r"\b(nästa vecka\s+|veckan efter\s+|på\s+|nästa\s+|i\s+)?(" + "|".join(VECKODAGAR)
                                     + r")(en|s)?\b", t)):
        if m.group(1) != "i " or m.group(3) != "s":  # "i lördags" är bakåt: inget framtida datum
            wd = VECKODAGAR.index(m.group(2))
            n = (wd - idag.weekday()) % 7 or 7
            if (m.group(1) or "").startswith(("nästa vecka", "veckan efter")):
                n += 7
            d = idag + timedelta(n)
    kl = None
    if (m := re.search(r"\b(?:kl(?:ockan|\.)?\s*)?(\d{1,2})[.:](\d{2})\b", t)):
        h, mi = int(m.group(1)), int(m.group(2))
        if h < 24 and mi < 60:
            kl = (h, mi)
    if kl is None and (m := re.search(rf"\b(?:kl(?:ockan|\.)?)\s*(halv\s+)?(\d{{1,2}}|{_TALORD})\b", t)):
        h = _tal(m.group(2))
        if h is not None and h < 24:
            kl = (h - 1, 30) if m.group(1) else (h, 0)
    if kl is None and (m := re.search(rf"\bhalv\s+(\d{{1,2}}|{_TALORD})\b", t)):  # "halv nio på söndag"
        h = _tal(m.group(1))
        if h is not None and 0 < h < 25:
            kl = (h - 1, 30)
    return d, kl, None


def kommande_dagar(idag: date, n: int = 7) -> str:
    return ", ".join(f"{VECKODAGAR[(idag + timedelta(i)).weekday()]} {(idag + timedelta(i)).day} "
                     f"{MANADER[(idag + timedelta(i)).month - 1][:3]}" for i in range(2, n + 2))

_MAN = "|".join(MANADER)
_DATUM = re.compile(r"\b(\d{1,2})(?::e|:a)?\s+(" + _MAN + r")\b(?:\s+(\d{4}))?")
_ISO = re.compile(r"\b(19\d\d|20\d\d)-(\d\d)-(\d\d)\b")
_FODD_AR = re.compile(r"\bföd(?:d|des)\b(?:\s+(?:år|den|\d{1,2}\s+(?:" + _MAN + r")))?\s+(19\d\d|20\d\d)\b", re.I)
_FYLLER_N = re.compile(r"\bfyller\s+(\d{1,3})\s+år\s+den\s+\d{1,2}\s+(?:" + _MAN + r")\s+(\d{4})\b")
_FYLLDE_N = re.compile(r"\bfyllde\s+(\d{1,3})\s+år\b(?:\s+den\s+\d{1,2}\s+(?:" + _MAN + r"))?\s+(\d{4})\b")
_BURSDAG = re.compile(r"\b(fyller år|fyller \d{1,3} år|fyllde \d{1,3} år|har födelsedag|född|föddes)\b", re.I)
INTE_NAMN = {"hon", "han", "jag", "vi", "den", "det", "min", "mitt", "hennes", "hans", "när", "innan", "pappa", "mamma",
             "familjen", "tvillingen", "tvillingens", "digitala", "född", "bor", "gift", "i", "på", "som", "de", "dom"}
_PRONOMEN = re.compile(r"^\s*(hon|han)\b", re.I)


def fodelsedagar(texts: list[str], namn: set[str] | None = None) -> dict[str, tuple[int | None, int | None, int | None]]:
    """Namn -> (dag, månad, födelseår) ur minnen som 'Ellie fyller år den 25 oktober (född 2018)', 'Elton Fröjd föddes
    år 2016-07-22', 'Ellie fyller 9 år den 25 oktober 2027', 'Evelina fyller år den 4 juli och fyllde 37 år 2026',
    'Robin och Rasmus fyller år den 4 januari'. namn: kända personer (entiteterna); då räknas bara de, så att ord som
    'Tvillingens' eller efternamnet 'Fröjd' aldrig blir personer. Personen är den som står närmast före uppgiften;
    'Hon/Han' i början av en mening syftar på föregående menings person."""
    out: dict[str, list] = {}
    kanda = {n for n in (namn or set()) if n.lower() not in INTE_NAMN}

    def personer(sats: str) -> list[tuple[int, str]]:
        if kanda:
            return sorted((m.start(), n) for n in kanda for m in re.finditer(rf"\b{re.escape(n)}\b", sats))
        return [(m.start(), m.group()) for m in re.finditer(r"\b[A-ZÅÄÖ][a-zåäöé]+\b", sats)
                if m.group().lower() not in INTE_NAMN and m.group().lower() not in MANADER]

    def satt(n, dag=None, man=None, ar=None):
        v = out.setdefault(n, [None, None, None])
        if dag and not v[0]:
            v[0], v[1] = dag, man
        if ar and not v[2]:
            v[2] = ar

    for text in texts:
        for rad in text.splitlines():
            forra = None
            for sats in re.split(r"(?<=[.;!?])\s+", rad):
                ps = personer(sats)
                if not ps and _PRONOMEN.match(sats) and forra:
                    ps = [(0, forra)]
                if not ps and forra and _BURSDAG.search(sats):  # "Född 4 januari 1988" efter "Robin Fröjd."
                    ps = [(0, forra)]
                if not ps:
                    continue
                forra = ps[0][1]

                def nara(pos):  # personen närmast före pos ("Marie (som fyllde 40 år 2026)" -> Marie)
                    fore = [n for p, n in ps if p <= pos]
                    return fore[-1] if fore else ps[0][1]
                if not _BURSDAG.search(sats):
                    continue
                for m in _ISO.finditer(sats):
                    satt(nara(m.start()), int(m.group(3)), int(m.group(2)), int(m.group(1)))
                for m in _DATUM.finditer(sats):
                    fore = sats[max(0, m.start() - 40):m.start()]
                    if not re.search(r"fyller år den|fyller \d{1,3} år den|fyllde \d{1,3} år den|födelsedag|född|föddes",
                                     fore, re.I):
                        continue  # "firade med kalas den 22 augusti" är inte födelsedagen
                    man = MANADER.index(m.group(2).lower()) + 1
                    vem = [n for p, n in ps if p <= m.start()]
                    # "Robin och Rasmus fyller år den 4 januari": båda
                    grupp = re.search(r"(\w+) och (\w+) fyller år", sats)
                    mottagare = [grupp.group(1), grupp.group(2)] if grupp and {grupp.group(1), grupp.group(2)} <= \
                        {n for _, n in ps} else [vem[-1] if vem else ps[0][1]]
                    for n in mottagare:
                        ar = int(m.group(3)) if m.group(3) and re.search(r"född|föddes", fore, re.I) else None
                        satt(n, int(m.group(1)), man, ar)
                for m in _FODD_AR.finditer(sats):
                    satt(nara(m.start()), ar=int(m.group(1)))
                for m in _FYLLER_N.finditer(sats):
                    satt(nara(m.start()), ar=int(m.group(2)) - int(m.group(1)))
                for m in _FYLLDE_N.finditer(sats):
                    satt(nara(m.start()), ar=int(m.group(2)) - int(m.group(1)))
    return {n: tuple(v) for n, v in out.items() if v[0] or v[2]}


def block(con=None, nu: datetime | None = None, extra: list[str] | None = None) -> str:
    """Tidsdelen av <bakgrund>. extra: fler texter att hitta födelsedagar i (personan)."""
    nu = nu or datetime.now()
    idag = nu.date()
    vecka = idag.isocalendar()[1]
    rader = [f"Det är {datum_text(idag, True)}, kl. {nu:%H:%M} ({dygn(nu.hour)}), vecka {vecka}. "
             f"Imorgon är det {datum_text(idag + timedelta(1))}. Sedan: {kommande_dagar(idag)}."]
    alla = hogtider(idag.year) + hogtider(idag.year + 1)
    nyss = [(d, n) for d, n in alla if 0 < (idag - d).days <= 3]
    snart = [(d, n) for d, n in alla if 0 <= (d - idag).days <= 30][:4]
    # de stora dagarna alltid med när de närmar sig (annars trängdes julafton ut av advent och lucia)
    for d, n in alla:
        if n in ("julafton", "nyårsafton", "midsommarafton", "påskafton") and 0 <= (d - idag).days <= 60 \
                and (d, n) not in snart:
            snart.append((d, n))
    snart.sort()
    if nyss:
        rader.append("Nyss: " + ", ".join(f"{n} ({ {1: 'igår', 2: 'i förrgår'}.get((idag - d).days, 'för tre dagar sedan')})"
                                          for d, n in nyss) + ".")
    if snart:
        rader.append("Högtider snart (inte födelsedagar): " + ", ".join(f"{n} {d.day} {MANADER[d.month - 1]} ({om_dagar((d - idag).days)})"
                                           for d, n in snart) + ".")
    if con is not None or extra:
        try:
            texts = list(extra or [])
            namn = None
            if con is not None:
                texts += [r[0] for r in con.execute("SELECT text FROM minnen WHERE giltig_till IS NULL AND "
                                                    "(text LIKE '%föd%' OR text LIKE '%fyller%' OR text LIKE '%fyllde%')")]
                try:
                    namn = {r[0] for r in con.execute("SELECT namn FROM entiteter WHERE typ = 'person'")} | {"Aina"}
                except Exception:
                    namn = None
            fd, alder = [], []
            for name, (dag, man, ar) in fodelsedagar(texts, namn).items():
                if dag is None:  # bara födelseåret
                    fd.append((999, f"{name} är ungefär {idag.year - ar} år (född {ar})"))
                    alder.append((idag.year - ar, f"{name} ungefär {idag.year - ar}"))
                    continue
                if ar:
                    fyllt = idag.year - ar - (1 if (idag.month, idag.day) < (man, dag) else 0)
                    alder.append((fyllt, f"{name} {fyllt}"))
                nasta = date(idag.year, man, dag)
                if nasta < idag:
                    nasta = date(idag.year + 1, man, dag)
                n = (nasta - idag).days
                if ar:
                    nar = "i år" if nasta.year == idag.year else "nästa år"
                    fd.append((n, f"{name} är {nasta.year - ar - (1 if n else 0)} år och fyller {nasta.year - ar} "
                                  f"den {dag} {MANADER[man - 1]} {nar}, {nasta.year} ({om_dagar(n)})"))
                else:
                    nar = "i år" if nasta.year == idag.year else "nästa år"
                    fd.append((n, f"{name} har födelsedag {dag} {MANADER[man - 1]} ({nar}, {om_dagar(n)})"))
            if fd:  # färdigräknat: modellen räknade fel på ålder och dagar kvar; direkt efter dagens datum
                rader.insert(1, "Födelsedagar (uträknade, lita på dem): " + "; ".join(t for _, t in sorted(fd)) + ".")
            if alder:  # egen kort rad först: i den långa raden läste modellen "fyller 9 ... 2027" som "fyllde nio"
                rader.insert(1, "Åldrar just nu (uträknade, lita på dem): "
                             + ", ".join(t for _, t in sorted(alder, key=lambda x: -x[0])) + " år.")
        except Exception as e:
            print("tid:", e, flush=True)
    return "\n".join(rader)
