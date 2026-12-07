"""Förinspelade reaktioner i Robins röst ("Hmm.", "Right, so...", "Oh!") som spelas direkt när turen är slut, medan
hjärnan formulerar svaret (research/som-en-riktig-manniska-2026-12-05.md, A2). Varje fras läses in tre gånger med
VoxCPM (röstservern på 8797) och den som Whisper hör bäst och som är lagom lång behålls. Skriver
ljud/kvitton/<språk>_<sort>_<n>.wav och ljud/kvitton/kvitton.json (gitignorerat: Robins röst).
  twin\\voice\\.venv\\Scripts\\python.exe twin\\voice\\rendera_kvitton.py"""
import difflib
import io
import json
import re
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
UT = HERE / "ljud" / "kvitton"
UT.mkdir(parents=True, exist_ok=True)
# sort: fraga (någon frågar något: tänker), pastaende (någon berättar: bekräftar), visar (någon visar något: förvånad)
# Längre reaktioner (2026-12-06): rösten är klar först 0,6-1,4 s efter turen när språkmodellen skriver samtidigt, och
# efter ett kort "Hmm." blev det en tyst lucka (mat_hack.py). 1,0-1,6 s tal täcker det, som när man tänker högt.
FRASER = {
    # Fler varianter (2026-12-07): i Meet-repetitionen började sex av sex svar med "Hmm/okay/so". Korta reaktioner
    # (~0,8 s) provades och gav en tyst lucka på 0,5-0,9 s före svaret (mat_hack.py), så längden är kvar.
    "en": {"fraga": ["Hmm, okay, so...", "Right, okay, so...", "Hmm, good question...", "Okay, so, well...",
                     "Yeah, so, hmm...", "Hmm, let me think...", "Well, let's see...", "Alright, so, basically...",
                     "Yeah, well, look...", "Oh, okay, yeah...", "So, here's the thing..."],
           "pastaende": ["Yeah, yeah, so...", "Mm, right, okay...", "Right, okay, so...", "Ha, yeah, fair enough...",
                         "Okay, yeah, sure...", "Alright, yeah..."],
           "visar": ["Ooh, okay, let me see what we have here...", "Oh! Okay, let me have a look at this...",
                     "Okay, let me see here, hmm..."]},
    "sv": {"fraga": ["Hmm, alltså, okej...", "Jaa, alltså...", "Okej, så, ja...", "Hmm, bra fråga...",
                     "Ja, du, får se...", "Jo, men alltså...", "Okej, så här är det..."],
           "pastaende": ["Mm, precis, ja...", "Ja, alltså...", "Ja, just det, okej...", "Okej, ja, absolut..."],
           "visar": ["Oj! Okej, får se vad vi har här...", "Okej, får se här, hmm..."]},
    "de": {"fraga": ["Hm, also, gute Frage, ja...", "Ja, also, lass mich überlegen...", "Gute Frage, also, hm..."],
           "pastaende": ["Ja, genau, also...", "Mhm, ja, also..."],
           "visar": ["Oh! Mal sehen, was wir hier haben...", "Okay, mal sehen, hm, ja..."]},
}


def say(text: str) -> bytes:
    req = urllib.request.Request("http://127.0.0.1:8797/say?humor=neutral", data=text.encode("utf-8"), method="POST")
    return urllib.request.urlopen(req, timeout=60).read()


def langd(wavb: bytes) -> float:
    with wave.open(io.BytesIO(wavb)) as w:
        return w.getnframes() / w.getframerate()


def main():
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")  # körs i brain\.venv (faster-whisper)
    norm = lambda s: re.sub(r"[^\wåäöß ]", "", s.lower()).split()
    nya = "--nya" in sys.argv  # läs bara in fraser som saknas i kvitton.json, behåll resten
    manifest = json.loads((UT / "kvitton.json").read_text(encoding="utf-8")) if nya else []
    finns = {(k["sprak"], k["text"]) for k in manifest}
    for sprak, sorter in FRASER.items():
        for sort, fraser in sorter.items():
            for i, text in enumerate(fraser):
                if (sprak, text) in finns:
                    continue
                bast = None
                for forsok in range(5 if nya else 3):
                    b = say(text)
                    d = langd(b)
                    with wave.open(io.BytesIO(b)) as w:
                        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                        sr = w.getframerate()
                    a16 = np.interp(np.arange(0, len(a), sr / 16000), np.arange(len(a)), a).astype(np.float32)
                    hort = " ".join(s.text for s in m.transcribe(a16, language=sprak, beam_size=3)[0])
                    lik = difflib.SequenceMatcher(None, norm(text), norm(hort)).ratio() if norm(text) else 0.0
                    # det viktiga är längden (runt 1,4 s, 0,9-2,2 s) och att det inte blev något helt annat
                    mal = 2.1 if sort == "visar" or sprak == "de" else 1.4  # bilder och tyska: hjärnan behöver längre
                    poang = lik - abs(d - mal) * 0.4 - (1.0 if d > mal + 0.8 or d < 0.9 else 0.0)
                    if not bast or poang > bast[0]:
                        bast = (poang, b, hort, d)
                fil = UT / f"{sprak}_{sort}_{i}.wav"
                fil.write_bytes(bast[1])
                manifest.append({"sprak": sprak, "sort": sort, "text": text, "fil": fil.name, "s": round(bast[3], 2),
                                 "hort": bast[2].strip()})
                print(f"{sprak} {sort:9s} {text!r:22s} {bast[3]:.2f} s  hörde {bast[2].strip()!r}", flush=True)
    (UT / "kvitton.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
