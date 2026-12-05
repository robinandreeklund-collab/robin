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
FRASER = {
    "en": {"fraga": ["Hmm.", "Hmm, so...", "Right, so...", "Okay, so...", "Ah, yeah..."],
           "pastaende": ["Yeah.", "Mm.", "Right."],
           "visar": ["Oh!", "Ooh, okay...", "Let me see..."]},
    "sv": {"fraga": ["Hmm.", "Hmm, alltså...", "Jaa...", "Okej, så..."],
           "pastaende": ["Mm.", "Ja."],
           "visar": ["Oj!", "Okej, får se..."]},
    "de": {"fraga": ["Hm.", "Also...", "Ja, also..."],
           "pastaende": ["Ja.", "Mhm."],
           "visar": ["Oh!", "Mal sehen..."]},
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
    manifest = []
    for sprak, sorter in FRASER.items():
        for sort, fraser in sorter.items():
            for i, text in enumerate(fraser):
                bast = None
                for forsok in range(3):
                    b = say(text)
                    d = langd(b)
                    with wave.open(io.BytesIO(b)) as w:
                        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                        sr = w.getframerate()
                    a16 = np.interp(np.arange(0, len(a), sr / 16000), np.arange(len(a)), a).astype(np.float32)
                    hort = " ".join(s.text for s in m.transcribe(a16, language=sprak, beam_size=3)[0])
                    lik = difflib.SequenceMatcher(None, norm(text), norm(hort)).ratio() if norm(text) else 0.0
                    # korta fraser: det viktiga är längden (0,3-1,4 s) och att det inte blev något helt annat
                    poang = lik - abs(d - 0.8) * 0.4 - (1.0 if d > 1.8 or d < 0.2 else 0.0)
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
