"""Jämför röstkvalitet och fart: vanlig Chatterbox (hela meningen) mot strömmande med 10, 7 och 5 avkodningssteg.
Sparar proven i prov/ och skriver ut tid till första ljud, RTF och röstlikhet mot Robins referensklipp."""
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402
from stream_tts import StreamTTS  # noqa: E402

REF = str(HERE / "ljud" / "referens_18s.wav")
tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
ve = tts.ve
ref_e = ve.embeds_from_wavs([librosa.load(REF, sr=16000)[0]], sample_rate=16000)[0]


def sim(wav, sr):
    e = ve.embeds_from_wavs([librosa.resample(wav, orig_sr=sr, target_sr=16000)], sample_rate=16000)[0]
    return float(np.dot(e, ref_e) / np.linalg.norm(e) / np.linalg.norm(ref_e))


text = "Hej gumman! Vet du vad, jag tycker vi cyklar ner till sjön i helgen, om vädret håller."
out = HERE / "prov"
out.mkdir(exist_ok=True)
for _ in range(2):  # uppvärmning
    tts.generate(text, language_id="sv", audio_prompt_path=REF)
t = time.perf_counter()
w = tts.generate(text, language_id="sv", audio_prompt_path=REF).squeeze(0).numpy()
dt = time.perf_counter() - t
sf.write(str(out / "kval_hel.wav"), w, tts.sr)
print(f"hel mening (vanlig):  första ljud {dt:.2f} s, RTF {dt / (len(w) / tts.sr):.2f}, likhet {sim(w, tts.sr):.3f}", flush=True)
for steps in (10, 7, 5):
    st_tts = StreamTTS(tts, REF, cfm_steps=steps)
    for _ in st_tts.stream("Hej, uppvärmning."):
        pass
    st = {}
    w = np.concatenate(list(st_tts.stream(text, stats=st)))
    sf.write(str(out / f"kval_strom_{steps}.wav"), w, tts.sr)
    print(f"strömmande {steps:2d} steg: första ljud {st['first']:.2f} s, RTF {st['total'] / st['audio']:.2f}, "
          f"likhet {sim(w, tts.sr):.3f}", flush=True)
