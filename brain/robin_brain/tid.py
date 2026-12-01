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


FODD = re.compile(r"\b([A-ZÅÄÖ][a-zåäöé]+)\b[^.\n]{0,60}?föd(?:d|des|ds|elsedag)\b[^.\n]{0,12}?"
                  r"(?:(\d{1,2})(?::e|:a)?\s+(" + "|".join(MANADER) + r")(?:\s+(\d{4}))?|(?:år\s+)?(\d{4}))")
INTE_NAMN = {"hon", "han", "jag", "vi", "den", "det", "min", "mitt", "hennes", "hans", "när", "innan", "robin anger",
             "anger", "säger", "berättar", "nämner"}


def fodelsedagar(texts: list[str]) -> dict[str, tuple[int | None, int | None, int | None]]:
    """Namn -> (dag, månad, år) ur texter som 'Ellie föddes den 25 oktober 2018' eller 'Elton föddes år 2016'.
    Hela datum vinner över bara år."""
    out = {}
    for t in texts:
        for m in FODD.finditer(t):
            # namnet närmast före "föd...": "Robin anger att Ellie föddes" -> Ellie
            names = [n for n in re.findall(r"\b[A-ZÅÄÖ][a-zåäöé]+\b", t[max(0, m.start() - 1):m.end()])
                     if n.lower() not in INTE_NAMN and n.lower() not in MANADER]
            if not names:
                continue
            name = names[-1] if m.group(1).lower() in INTE_NAMN or len(names) > 1 else m.group(1)
            if m.group(2):
                val = (int(m.group(2)), MANADER.index(m.group(3).lower()) + 1, int(m.group(4)) if m.group(4) else None)
            else:
                val = (None, None, int(m.group(5)))
            old = out.get(name)
            if old is None or (old[0] is None and val[0] is not None):
                out[name] = val if not (old and val[2] is None) else (val[0], val[1], old[2])
    return out


def block(con=None, nu: datetime | None = None, extra: list[str] | None = None) -> str:
    """Tidsdelen av <bakgrund>. extra: fler texter att hitta födelsedagar i (personan)."""
    nu = nu or datetime.now()
    idag = nu.date()
    vecka = idag.isocalendar()[1]
    rader = [f"Det är {datum_text(idag, True)}, kl. {nu:%H:%M} ({dygn(nu.hour)}), vecka {vecka}. "
             f"Imorgon är det {datum_text(idag + timedelta(1))}."]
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
        rader.append("Snart: " + ", ".join(f"{n} {d.day} {MANADER[d.month - 1]} ({om_dagar((d - idag).days)})"
                                           for d, n in snart) + ".")
    if con is not None or extra:
        try:
            texts = list(extra or [])
            if con is not None:
                texts += [r[0] for r in con.execute("SELECT text FROM minnen WHERE text LIKE '%föd%'")]
            fd = []
            for name, (dag, man, ar) in fodelsedagar(texts).items():
                if dag is None:  # bara födelseåret
                    fd.append((999, f"{name} är ungefär {idag.year - ar} år (född {ar})"))
                    continue
                nasta = date(idag.year, man, dag)
                if nasta < idag:
                    nasta = date(idag.year + 1, man, dag)
                n = (nasta - idag).days
                if ar:
                    fd.append((n, f"{name} är {nasta.year - ar - (1 if n else 0)} år, fyller {nasta.year - ar} "
                                  f"den {dag} {MANADER[man - 1]} ({om_dagar(n)})"))
                else:
                    fd.append((n, f"{name} har födelsedag {dag} {MANADER[man - 1]} ({om_dagar(n)})"))
            if fd:
                rader.append("Familjen: " + "; ".join(t for _, t in sorted(fd)) + ".")
        except Exception as e:
            print("tid:", e, flush=True)
    return "\n".join(rader)
