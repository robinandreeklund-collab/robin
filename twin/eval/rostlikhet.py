"""Vilket referensklipp får röstklonen (Chatterbox) att låta mest som Robin? Mätt, inte gissat.

Kandidater: nuvarande referens (laptop), Pocket-klippen och pratdelarna ur videoinspelningen (mobilens
inspelningsläge, med tidsmarkeringar per humör). Klonen säger samma meningar med varje kandidat, och en oberoende
talarverifierare (microsoft/wavlm-base-plus-sv) mäter hur lika det är Robins riktiga röst: andra delar av
inspelningarna än referenserna (facit), både från videon och från Pocket (olika mikrofoner, så att rummet inte avgör).
Taket: hur lika två riktiga klipp av Robin är varandra.

Allt stannar lokalt: twin/private/eval/rost/.

  twin\\voice\\.venv\\Scripts\\python.exe twin\\eval\\rostlikhet.py twin\\private\\video\\inspelning_<id>.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
VOICE = TWIN / "voice"
OUT = TWIN / "private" / "eval" / "rost"
SR = 24000
REF_S = 15.0
MENINGAR = ["Hej! Vad roligt att se dig. Hur har du haft det idag?",
            "Kom hit, gumman. Det ordnar sig, vi tar det lugnt tillsammans.",
            "Vi vann! Det var helt fantastiskt, jag är så stolt över dig!",
            "Jag jobbar med Crewlo, en plattform som hjälper företag att få saker gjorda."]
PRATA = ["prata_dag", "prata_glad", "prata_lugn", "prata_bestamd", "prata_skratt", "prata_fritt"]


def load(path, sr=SR):
    w, _ = librosa.load(str(path), sr=sr, mono=True)
    return w


def norm(w):  # samma nivå på alla referenser
    return (w / (np.sqrt(np.mean(w ** 2)) + 1e-9) * 0.08).clip(-1, 1).astype(np.float32)


def speech_windows(meta):
    """(id, start, slut) för Robins eget prat, där mobilen inte pratade."""
    tal = meta.get("tal", [])
    out = []
    for s in meta["steg"]:
        if s["typ"] in ("prata", "mening"):
            a, b = s["start"] + 0.3, s["slut"] - 0.1
            if not any(t0 < b and t1 > a for t0, t1 in tal):
                out.append((s["id"], a, b))
    return out


class SV:
    """Oberoende talarverifiering (WavLM, x-vector)."""

    def __init__(self):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().cuda()

    def emb(self, w24):
        w = librosa.resample(w24, orig_sr=SR, target_sr=16000)
        x = self.fe(w, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.no_grad():
            e = self.m(**x).embeddings[0].cpu().numpy()
        return e / np.linalg.norm(e)


def chunks(w, n_s=5.0, skip=()):
    n = int(n_s * SR)
    out = []
    for i in range(0, len(w) - n, n):
        if any(a <= i / SR < b or a < (i + n) / SR <= b for a, b in skip):
            continue
        c = w[i:i + n]
        if np.sqrt(np.mean(c ** 2)) > 0.01:  # inte tystnad
            out.append(c)
    return out


def main(video):
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(video).with_suffix(".json").read_text(encoding="utf-8"))
    vwav = OUT / "video.wav"
    if not vwav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", str(SR), str(vwav)], check=True)
    v = load(vwav)
    pocket = load(VOICE / "ljud" / "robin_full_24k.wav")

    # --- kandidater ---
    cands = {"laptop (nu)": load(VOICE / "ljud" / "referens_laptop.wav"),
             "pocket_18s": load(VOICE / "ljud" / "referens_18s.wav"),
             "pocket_15s": pocket[int(60 * SR):int((60 + REF_S) * SR)]}
    used = []   # delar av videon som blev referenser (inte facit)
    wins = {sid: (a, b) for sid, a, b in speech_windows(meta)}
    for sid in PRATA:
        if sid in wins:
            a, b = wins[sid]
            a2 = a + 0.7
            cands[f"video_{sid.split('_')[1]}"] = v[int(a2 * SR):int(min(b, a2 + REF_S) * SR)]
            used.append((a2, a2 + REF_S))
    # en längre blandning: lugnt + dag (Chatterbox använder bara de första ~10 s, men bredare röstläge kan hjälpa)
    for name in list(cands):
        sf.write(OUT / f"ref_{name.split(' ')[0]}.wav", norm(cands[name]), SR)

    # --- facit: Robins riktiga röst, aldrig samma bitar som referenserna ---
    real_v = []
    for sid, a, b in speech_windows(meta):
        seg = v[int(a * SR):int(b * SR)]
        real_v += chunks(seg, skip=[(x - a, y - a) for x, y in used])
    real_p = chunks(pocket, skip=[(55, 80)])
    print(f"facit: {len(real_v)} videoklipp, {len(real_p)} Pocket-klipp (5 s)", flush=True)

    sv = SV()
    ev = np.stack([sv.emb(c) for c in real_v])
    ep = np.stack([sv.emb(c) for c in real_p])
    cv, cp = ev.mean(0), ep.mean(0)
    cv, cp = cv / np.linalg.norm(cv), cp / np.linalg.norm(cp)
    tak_v = float(np.mean(ev @ cv))
    tak_p = float(np.mean(ep @ cp))
    kors = float(np.mean(ev @ cp) + np.mean(ep @ cv)) / 2
    print(f"taket (riktig Robin): video mot video {tak_v:.3f}, Pocket mot Pocket {tak_p:.3f}, "
          f"video mot Pocket {kors:.3f}", flush=True)

    # --- klonen med varje kandidat ---
    sys.path.insert(0, str(VOICE))
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    rows = []
    for name in cands:
        ref = OUT / f"ref_{name.split(' ')[0]}.wav"
        sims_v, sims_p, ve = [], [], []
        tts.prepare_conditionals(str(ref), exaggeration=0.5)
        ref_ve = None
        for i, text in enumerate(MENINGAR):
            torch.manual_seed(1000 + i)
            wav = tts.generate(text, language_id="sv", exaggeration=0.5, cfg_weight=0.5).squeeze(0).cpu().numpy()
            sf.write(OUT / f"klon_{name.split(' ')[0]}_{i}.wav", wav, SR)
            e = sv.emb(wav)
            sims_v.append(float(e @ cv))
            sims_p.append(float(e @ cp))
        rows.append((name, np.mean(sims_v), np.mean(sims_p), (np.mean(sims_v) + np.mean(sims_p)) / 2))
        print(f"  {name:16} likhet video {np.mean(sims_v):.3f}  Pocket {np.mean(sims_p):.3f}", flush=True)

    rows.sort(key=lambda r: -r[3])
    print("\nRESULTAT (högre = mer lik Robin; taket = riktig Robin mot riktig Robin)")
    print(f"{'referens':16} {'video':>6} {'Pocket':>7} {'snitt':>6}")
    for name, a, b, m in rows:
        print(f"{name:16} {a:6.3f} {b:7.3f} {m:6.3f}")
    print(f"{'(taket)':16} {tak_v:6.3f} {tak_p:7.3f} {(tak_v + tak_p) / 2:6.3f}   (korsat video/Pocket {kors:.3f})")
    (OUT / "resultat.json").write_text(json.dumps({"rader": rows, "tak": [tak_v, tak_p, kors]}, ensure_ascii=False,
                                                  default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
