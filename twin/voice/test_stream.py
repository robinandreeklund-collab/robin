"""Mäter strömmande röst: tid till första ljudbit och total tid, och sparar resultatet för att lyssna."""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402
from stream_tts import StreamTTS  # noqa: E402

t = time.perf_counter()
tts = StreamTTS(ChatterboxMultilingualTTS.from_pretrained(device="cuda"), str(HERE / "ljud" / "referens_18s.wav"))
print(f"laddad {time.perf_counter() - t:.1f} s", flush=True)
texts = ["Hej!", "Hej gumman, hur har du haft det i skolan idag?",
         "Vet du vad, jag tycker vi cyklar ner till sjön i helgen om vädret håller, och tar med oss lite fika."]
(HERE / "prov").mkdir(exist_ok=True)
for rnd in range(2):  # första varvet värmer upp
    for i, text in enumerate(texts):
        st, chunks = {}, []
        for c in tts.stream(text, stats=st):
            chunks.append(c)
        if rnd == 1:
            sf.write(str(HERE / "prov" / f"strom_{i}.wav"), np.concatenate(chunks), tts.sr)
            print(f"{text[:40]:42s} första ljud {st['first']:.2f} s, {len(chunks)} bitar, "
                  f"{st['audio']:.1f} s ljud på {st['total']:.2f} s (RTF {st['total'] / max(st['audio'], .01):.2f})", flush=True)
