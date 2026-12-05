"""Siffror som ord på rätt språk innan texten går till rösten. VoxCPM fortsätter från Robins svenska referensklipp och
läste därför "5090" och "3.5" på svenska mitt i engelska meningar (Meet-demon 2026-12-05). Textningen behåller
siffrorna; bara det som läses upp skrivs om. Svenska lämnas som den är (modellen läser svenska siffror rätt)."""
import re

EN_1 = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
       "seventeen eighteen nineteen".split()
EN_10 = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
DE_1 = "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn " \
       "siebzehn achtzehn neunzehn".split()
DE_10 = "_ _ zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()


def _en(n: int) -> str:
    if n < 20:
        return EN_1[n]
    if n < 100:
        return EN_10[n // 10] + ("-" + EN_1[n % 10] if n % 10 else "")
    if n < 1000:
        return EN_1[n // 100] + " hundred" + (" " + _en(n % 100) if n % 100 else "")
    if n < 1_000_000:
        return _en(n // 1000) + " thousand" + (" " + _en(n % 1000) if n % 1000 else "")
    if n < 1_000_000_000:
        return _en(n // 1_000_000) + " million" + (" " + _en(n % 1_000_000) if n % 1_000_000 else "")
    return _en(n // 1_000_000_000) + " billion" + (" " + _en(n % 1_000_000_000) if n % 1_000_000_000 else "")


def _de(n: int) -> str:
    if n < 20:
        return "ein" if n == 1 and False else DE_1[n]
    if n < 100:
        e = n % 10
        return (("ein" if e == 1 else DE_1[e]) + "und" if e else "") + DE_10[n // 10]
    if n < 1000:
        return ("ein" if n // 100 == 1 else DE_1[n // 100]) + "hundert" + (_de(n % 100) if n % 100 else "")
    if n < 1_000_000:
        return ("ein" if n // 1000 == 1 else _de(n // 1000)) + "tausend" + (_de(n % 1000) if n % 1000 else "")
    return _de(n // 1_000_000) + " Millionen" + (" " + _de(n % 1_000_000) if n % 1_000_000 else "")


def _par(n: int, f, sprak: str) -> str:
    """Fyrsiffriga årtal och modellnummer läses i par: 5090 "fifty ninety", 2026 "twenty twenty-six"."""
    a, b = divmod(n, 100)
    if b == 0:
        return f(a) + (" hundred" if sprak == "en" else "hundert")
    if b < 10:
        return f(a) + (" oh " + f(b) if sprak == "en" else " null " + f(b))
    return f(a) + " " + f(b)


ENHET = {"en": {"%": " percent", "ms": " milliseconds", "s": " seconds", "GB": " gigabytes", "W": " watts",
                "B": " billion", "fps": " frames per second", "Hz": " hertz", "kHz": " kilohertz"},
         "de": {"%": " Prozent", "ms": " Millisekunden", "s": " Sekunden", "GB": " Gigabyte", "W": " Watt",
                "B": " Milliarden", "fps": " Bilder pro Sekunde", "Hz": " Hertz", "kHz": " Kilohertz"}}
TAL = re.compile(r"(?<![\w.])(\d{1,3}(?:[ ,]\d{3})+|\d+)(?:([.,])(\d+))?(?:\s?(%|ms|fps|kHz|Hz|GB|W|s|B)\b|(%))?")


def skriv(text: str, sprak: str | None) -> str:
    if sprak not in ("en", "de") or not re.search(r"\d", text or ""):
        return text
    f = _en if sprak == "en" else _de
    punkt = " point " if sprak == "en" else " Komma "

    def ord_(m):
        heltal, sep, dec, enhet = m.group(1), m.group(2), m.group(3), m.group(4) or m.group(5)
        n = int(re.sub(r"[ ,]", "", heltal))
        if sep and dec is not None and (sep == "." or sprak == "de"):  # 3.5 / 0,3 (tyska): decimaltal
            ut = f(n) + punkt + " ".join(f(int(c)) for c in dec)
        else:
            if sep and dec is not None:  # "1,523" på engelska är tusental
                n, dec = int(heltal + dec), None
            ut = _par(n, f, sprak) if 1100 <= n <= 9999 and n % 1000 and not enhet and len(heltal) == 4 else f(n)
        return ut + (ENHET[sprak].get(enhet, "") if enhet else "")
    return TAL.sub(ord_, text)


if __name__ == "__main__":
    for s in ["I run on one RTX 5090 with 32 GB.", "Qwen 3.5, 9B parameters, 25 fps.", "First audio after 0.3 s, about 250 ms.",
              "In 2026 we hit 85% on 79 questions, 1,523 pairs.", "It draws 340 to 440 W of 600."]:
        print(skriv(s, "en"))
    print(skriv("Ich laufe auf einer RTX 5090 mit 32 GB, Antwort nach 0,3 s und 85%.", "de"))
