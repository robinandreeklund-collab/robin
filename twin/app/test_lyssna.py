"""Testar lyssna.py: textregler (refine, halva meningar) och strömmande lyssning på Robins sparade yttranden
(twin/voice/samtal/, gitignorerat). Varje yttrande strömmas i realtid i bitar om 0,2 s följt av tystnad, och
tiden från att talet slutar till att servern säger "klar" mäts. Ett prov delas också med en paus mitt i.

  brain\\.venv\\Scripts\\python.exe twin\\app\\test_lyssna.py
"""
import os
import site
import sys
import time
from pathlib import Path

import numpy as np
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import lyssna  # noqa: E402

# ---- textregler ----
for spoken, want in [("40 reglar, nej förlåt, 50 reglar", "50 reglar."), ("eh jag jag tror det", "Jag tror det."),
                     ("Nej, det blir bra", "Nej, det blir bra.")]:
    got = lyssna.refine(spoken)
    print(f"refine {'OK ' if got == want else 'FEL'} {spoken!r} -> {got!r}")
for text, want in [("Men i grund och botten är ju...", True), ("Kan du förklara?", False), ("Att fixa och", True),
                   ("Jag tror att", True), ("Det var en bra dag.", False),
                   ("Hur gammal är du då?", False), ("Vi åkte dit och.", True), ("Jag har varit där också", True)]:
    print(f"halv mening {'OK ' if lyssna.looks_unfinished(text) == want else 'FEL'} {text!r}")

# ---- strömmande ----
for sp in site.getsitepackages():
    for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
        if (p := Path(sp) / sub).exists():
            os.add_dll_directory(str(p))
            os.environ["PATH"] = str(p) + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

model = WhisperModel(snapshot_download("KBLab/kb-whisper-large", allow_patterns=[
    "model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"]),
    device="cuda", compute_type="int8_float16")
VOCAB = "Robin, Evelina, Elton, Ellie, Tula, Hjo, Crewlo, Vättaporten."


def transcribe(a):
    segs, _ = model.transcribe(a, language="sv", beam_size=5, vad_filter=False, initial_prompt=VOCAB,
                               condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()


transcribe(np.zeros(16000, np.float32))
sessions = lyssna.Sessions(transcribe)
rng = np.random.default_rng(0)


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()


def stream(name, x48, sr=48000):
    """x48: float32. Strömmar i realtid, ger (text, sekunder från talets slut till klar)."""
    speech_end = len(x48) / sr
    x = np.concatenate([x48, rng.normal(0, 0.002, int(3.0 * sr)).astype(np.float32)])
    chunk = int(0.2 * sr)
    sess = sessions.get(name, sr)
    t0 = time.perf_counter()
    for i in range(0, len(x), chunk):
        target = t0 + (i + chunk) / sr
        time.sleep(max(0, target - time.perf_counter()))
        st = sess.add((np.clip(x[i:i + chunk], -1, 1) * 32767).astype("<i2").tobytes(), False)
        if st["state"] != "listening":
            sessions.drop(name)
            return st, time.perf_counter() - t0 - speech_end
    return {"state": "slut utan beslut", "partial": st.get("partial")}, None


clips = sorted((HERE.parent / "voice" / "samtal").glob("*/*.wav"))
waits = []
for c in clips:
    x, sr = read_wav(c)
    st, wait = stream(c.stem, x, sr)
    waits.append(wait or 0)
    print(f"{c.stem}: {st['state']:6s} efter {wait if wait is None else round(wait, 2)} s | {st.get('text') or st.get('partial')!r} "
          f"(förut: {(c.with_suffix('.txt')).read_text(encoding='utf-8')!r})")
print(f"väntan efter talet: median {np.median(waits):.2f} s")

# Paus mitt i: klippen har redan ca 0,7 s tystnad i slutet; + 0,5 s ger ca 1,2 s paus (mellan PAUSE_MS och LONG_MS).
# En halv mening följd av en paus ska bli ETT yttrande; en färdig fråga följd av samma paus ska avslutas.
by = {c.stem: c for c in clips}
gap = rng.normal(0, 0.002, int(0.5 * 48000)).astype(np.float32)
for a, b, want in [("125704", "125802", "ett yttrande"), ("125650", "125802", "delas efter första")]:
    if a in by and b in by:
        xa, sr = read_wav(by[a])
        xb, _ = read_wav(by[b])
        st, wait = stream("paus" + a, np.concatenate([xa, gap, xb]), sr)
        print(f"paus efter {by[a].with_suffix('.txt').read_text(encoding='utf-8')!r} (vill: {want}): "
              f"{st['state']} | {st.get('text') or st.get('partial')!r}")
