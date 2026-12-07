"""Riktiga skratt: ljud och ansiktsrörelse ur samma bildrutor i Robins video (steget "Skratta" i inspelningen
2026-11-30, twin/private/video/, lokalt, aldrig i git).

Förut var ansiktets skratt ett leende plus en käke som gungade i en sinusvåg (GESTER_AF["skratta"]), och ljudet var
läst av rösten. Robin 2026-12-07: "reaktionen på avataren är inte ett skratt. helt onaturligt." Här klipps hans
riktiga skratt ut: ljudet (24 kHz) och rörelsekoderna för exakt de bildrutorna (trana_data.py: prata_skratt_rd,
25 bilder/s). Motorn spelar upp rörelsen bild för bild i takt med ljudet (af_motor.Session.lagg_repris).

  brain/.venv/Scripts/python.exe twin/avatarforcing/skratt_data.py            (listar kandidaterna)
  brain/.venv/Scripts/python.exe twin/avatarforcing/skratt_data.py --klipp 1.8-3.84,17.68-19.16
(avsnittet är mest tal: en vits. Skratten är ljudet utan ord, 1,8-3,8 s och 17,7-19,2 s in i avsnittet.)

Skriver private/skratt/skratt.npz (rörelsen) och twin/voice/ljud/skratt/akta_N.wav (ljudet), båda gitignorerade.
"""
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VID = HERE.parent / "private" / "video"
UT = HERE / "private" / "skratt"
LJUD = HERE.parent / "voice" / "ljud" / "skratt"
FPS = 25


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    meta = json.loads((VID / "inspelning_20261130_192402.json").read_text(encoding="utf-8"))
    steg = next(s for s in meta["steg"] if s["id"] == "prata_skratt")
    rd = np.load(HERE / "private" / "trana" / "data.npz")["prata_skratt_rd"].astype(np.float32)
    pr = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(steg["start"]), "-to", str(steg["slut"]), "-i",
                         str(VID / meta["video"]), "-vn", "-ac", "1", "-ar", "24000", "-f", "f32le", "pipe:1"],
                        capture_output=True, check=True)
    a = np.frombuffer(pr.stdout, np.float32)
    n = min(len(rd), len(a) * FPS // 24000)
    hop = 24000 // FPS
    rms = np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2)) for i in range(n)])
    golv = np.percentile(rms, 15)
    hog = rms > max(golv * 4, 0.012)
    # sammanhängande ljud, luckor upp till 0,3 s (andningen mellan "ha"-stötarna) hör till samma skratt
    seg, i = [], 0
    while i < n:
        if not hog[i]:
            i += 1
            continue
        j, tyst = i, 0
        while j < n and tyst <= 7:
            tyst = 0 if hog[j] else tyst + 1
            j += 1
        seg.append((i, j - tyst))
        i = j
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    a16 = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.float32)
    ordlista = [(w.start, w.end, w.word) for s in m.transcribe(a16, language="sv", word_timestamps=True, beam_size=5)[0]
                for w in (s.words or [])]
    kand = []
    for k, (i, j) in enumerate(seg):
        t0, t1 = i / FPS, j / FPS
        if t1 - t0 < 0.6:
            continue
        ordh = [w for w in ordlista if w[0] < t1 and w[1] > t0]
        # skrattets rytm: hur mycket ljudstyrkan pulserar 3-7 gånger per sekund
        e = rms[i:j] - rms[i:j].mean()
        sp = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2
        f = np.fft.rfftfreq(len(e), 1 / FPS)
        puls = float(sp[(f >= 3) & (f <= 7)].sum() / max(sp[f > 0.5].sum(), 1e-9))
        ror = float(np.abs(np.diff(rd[i:j], axis=0)).mean())
        kand.append((len(kand), i, j))
        print(f"{len(kand) - 1:2d}  {t0:5.2f}-{t1:5.2f} s ({t1 - t0:.2f} s)  ljud {rms[i:j].mean():.3f}  puls {puls:.2f}  "
              f"rörelse {ror:.4f}  ord: {''.join(w[2] for w in ordh).strip()!r}", flush=True)
    if "--klipp" in sys.argv:  # egna gränser i sekunder ("1.7-3.9,17.6-19.2"): skratten ligger inne i talet
        kand = [(k, int(float(p.split("-")[0]) * FPS), int(float(p.split("-")[1]) * FPS))
                for k, p in enumerate(sys.argv[sys.argv.index("--klipp") + 1].split(","))]
        val = list(range(len(kand)))
    elif "--spara" in sys.argv:
        val = [int(x) for x in sys.argv[sys.argv.index("--spara") + 1].split(",")]
    else:
        return
    UT.mkdir(parents=True, exist_ok=True)
    LJUD.mkdir(parents=True, exist_ok=True)
    for gammal in LJUD.glob("akta_*.wav"):
        gammal.unlink()
    data = {}
    FORE, EFTER = 4, 8  # bilder före ljudet (munnen öppnas, inandningen) och efter (leendet klingar av)
    for nr, v in enumerate(val, 1):
        _, i, j = kand[v]
        i0, j1 = max(0, i - FORE), min(n, j + EFTER)
        x = a[i0 * hop:j1 * hop].copy()
        x *= min(4.0, 0.5 / max(np.abs(x).max(), 1e-6))  # toppen på 0,5, som röstens nivå
        ton = int(0.03 * 24000)
        x[:ton] *= np.linspace(0, 1, ton)
        x[-ton:] *= np.linspace(1, 0, ton)
        with wave.open(str(LJUD / f"akta_{nr}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((x * 32767).clip(-32768, 32767).astype("<i2").tobytes())
        data[f"akta_{nr}"] = rd[i0:j1].astype(np.float16)
        print(f"akta_{nr}: {(j1 - i0) / FPS:.2f} s, {j1 - i0} bilder", flush=True)
    np.savez(UT / "skratt.npz", **data)


if __name__ == "__main__":
    main()
