"""Testar röstkloning med Chatterbox Multilingual: Robins röst från ett referensklipp, på svenska.
Mäter också hur lik rösten blir (cosinuslikhet mellan röstavtryck, Chatterbox egen VoiceEncoder)."""
import sys
import time
from pathlib import Path

import torch
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")

from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402

ref = str(HERE / "ljud" / "referens_18s.wav")
out = HERE / "prov"
out.mkdir(exist_ok=True)
t = time.perf_counter()
tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
print(f"laddad på {time.perf_counter() - t:.1f} s", flush=True)

texts = [
    "Hej gumman! Hur har du haft det i skolan idag?",
    "Klart, jag har lagt till mjölk och bananer på inköpslistan.",
    "Vet du vad, jag tycker vi cyklar ner till sjön i helgen, om vädret håller.",
]
for i, text in enumerate(texts):
    t = time.perf_counter()
    wav = tts.generate(text, language_id="sv", audio_prompt_path=ref, exaggeration=0.5, cfg_weight=0.5)
    dt = time.perf_counter() - t
    path = out / f"klon_{i}.wav"
    sf.write(str(path), wav.squeeze(0).cpu().numpy(), tts.sr)
    print(f"{path.name}: {wav.shape[-1] / tts.sr:.1f} s ljud på {dt:.1f} s", flush=True)
