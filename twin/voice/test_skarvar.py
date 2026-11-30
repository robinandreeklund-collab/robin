"""Mäter skarvarna i den strömmande rösten: hur mycket bitarna (avkodade var för sig, med överlapp) skiljer sig från
samma talpolletter avkodade i ett svep. Med slumpbrus per bit mot fast brus (stream_tts._install_fixed_noise).
Sparar prov i prov/skarv_*.wav."""
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402
from stream_tts import CTX, HOLD, SPT, StreamTTS  # noqa: E402

tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
st = StreamTTS(tts, str(HERE / "ljud" / "referens_laptop.wav"), cfm_steps=5)
text = "Jag minns att vi bodde i ett gult trähus i Gate, och på sommaren åkte jag moppe överallt med kompisarna."


def logmel(w):
    m = librosa.feature.melspectrogram(y=w, sr=24000, n_fft=1024, hop_length=240, n_mels=80)
    return np.log(m + 1e-5)


def streamed(tokens):
    """Som StreamTTS.stream: bitar vid 20, 35, 60, 85 ... polletter, fönster med CTX bakåt, HOLD kvarhållet."""
    ends = [20, 35] + list(range(60, len(tokens), 25)) + [len(tokens)]
    out, emitted, seams = np.zeros(0, np.float32), 0, []
    for e in ends:
        if e > len(tokens):
            continue
        w0 = max(0, emitted // SPT - CTX)
        part = st._decode(tokens[:e], w0, final=True)
        full = np.zeros(SPT * w0 + len(part), np.float32)
        full[SPT * w0:] = part
        end = len(full) if e == len(tokens) else max(emitted, len(full) - HOLD)
        if end > emitted:
            out = np.concatenate([out, full[emitted:end]])
            seams.append(len(out))
            emitted = end
    return out, seams[:-1]


with torch.inference_mode():
    torch.manual_seed(7)
    tokens = list(st._tokens(text))
    for fixed in (False, True):
        st.fixed_noise = fixed
        ref = st._decode(tokens, 0, final=True)
        s, seams = streamed(tokens)
        n = min(len(ref), len(s))
        a, b = logmel(ref[:n]), logmel(s[:n])
        diff = np.abs(a - b).mean(axis=0)
        seam_frames = [x // 240 for x in seams]
        near = np.concatenate([diff[max(0, f - 5):f + 5] for f in seam_frames]) if seam_frames else diff
        print(f"{'fast brus' if fixed else 'slumpbrus'}: skillnad mot hel avkodning {diff.mean():.3f}, "
              f"vid skarvarna {near.mean():.3f} ({len(seams)} skarvar)", flush=True)
        sf.write(str(HERE / "prov" / f"skarv_{'fast' if fixed else 'slump'}.wav"), s, 24000)
