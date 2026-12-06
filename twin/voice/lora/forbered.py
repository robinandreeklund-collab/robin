"""Träningsdata för röst-LoRA (research/stacken-under-huven-2026-12-06.md, steg 2): Robins egna inspelningar delas i
yttranden om 3-12 s, skrivs ut med KB-Whisper och filtreras med en oberoende talarverifierare så att bara Robins röst
kommer med (aldrig någon annan som hörs i bakgrunden).

Allt stannar lokalt: ljud och utskrifter i twin/private/voice_lora/ (gitignorerat).

  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/forbered.py
"""
import json
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

TWIN = Path(__file__).resolve().parents[2]
LJUD = TWIN / "voice" / "ljud"
UT = TWIN / "private" / "voice_lora"
SR = 16000
REF = LJUD / "referens_video.wav"
# Robins egna inspelningar (Pocket-självpresentationerna och videons tal). Referensklippen hålls utanför: de är
# prompten vid generering, och provet ska höras mot röst som modellen inte tränats på.
KALLOR = [LJUD / "Självpresentation och bakgrund-audio.mp3", LJUD / "Personlig presentation av Robin-audio.mp3",
          *sorted((TWIN / "private" / "video").glob("inspelning_*.mp4")), *sorted((TWIN / "private" / "video").glob("2026*.mp4")),
          # intervjuläget: Robins egna yttranden i appen (bara när röst och kamera sa Robin; barnens sparas aldrig)
          *sorted((TWIN / "voice" / "samtal").glob("*/*.wav"))]
MIN_S, MAX_S = 3.0, 12.0
LIKHET_MIN = 0.86  # talarverifieraren: under detta räknas biten inte som Robin


def las(p: Path) -> np.ndarray:
    if p.suffix == ".mp4":
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                           capture_output=True, check=True)
        return np.frombuffer(r.stdout, np.float32).copy()
    return librosa.load(p, sr=SR, mono=True)[0]


def yttranden(w: np.ndarray, min_s: float = MIN_S) -> list[tuple[int, int]]:
    """Talbitar (tystnad > 35 dB under toppen delar), ihopslagna till 3-12 s."""
    delar = librosa.effects.split(w, top_db=35, frame_length=1024, hop_length=256)
    ut, a, b = [], None, None
    for s, e in delar:
        if a is None:
            a, b = s, e
        elif (e - a) / SR <= MAX_S and (s - b) / SR < 0.6:
            b = e
        else:
            if (b - a) / SR >= min_s:
                ut.append((a, b))
            a, b = s, e
    if a is not None and (b - a) / SR >= min_s:
        ut.append((a, b))
    return [(max(0, a - int(0.1 * SR)), min(len(w), b + int(0.15 * SR))) for a, b in ut if (b - a) / SR <= MAX_S + 1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from transformers import AutoFeatureExtractor, WavLMForXVector
    (UT / "ljud").mkdir(parents=True, exist_ok=True)
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().cuda()

    def emb(w):
        x = fe(w, sampling_rate=SR, return_tensors="pt").to("cuda")
        with torch.no_grad():
            e = sv(**x).embeddings[0].cpu().numpy()
        return e / np.linalg.norm(e)
    ref_e = emb(las(REF))
    path = snapshot_download("KBLab/kb-whisper-large", allow_patterns=["config.json", "preprocessor_config.json",
                             "model.bin", "tokenizer.json", "vocabulary.json"], local_files_only=True)
    asr = WhisperModel(path, device="cuda", compute_type="int8_float16")
    rader, bort, tot = [], 0, 0.0
    for k in KALLOR:
        if not k.exists():
            continue
        w = las(k)
        for i, (a, b) in enumerate(yttranden(w, 1.5 if k.parent.parent.name == "samtal" else MIN_S)):
            bit = w[a:b]
            lik = float(emb(bit) @ ref_e)
            if lik < LIKHET_MIN:
                bort += 1
                continue
            segs, info = asr.transcribe(bit, language="sv", beam_size=5, vad_filter=False)
            text = " ".join(s.text.strip() for s in segs).strip()
            if len(text.split()) < 3:
                continue
            namn = f"samtal_{k.parent.name}_{k.stem}" if k.parent.parent.name == "samtal" else k.stem[:20].replace(" ", "_")
            fil = UT / "ljud" / f"{namn}_{i:03d}.wav"
            sf.write(fil, bit, SR)
            rader.append({"audio": str(fil), "text": text, "likhet": round(lik, 3), "s": round(len(bit) / SR, 2)})
            tot += len(bit) / SR
        if k.parent.parent.name != "samtal" or k == KALLOR[-1]:
            print(f"{k.name}: {len(rader)} yttranden hittills, {tot / 60:.1f} min", flush=True)
    rng = np.random.default_rng(0)
    rng.shuffle(rader)
    n_val = max(3, len(rader) // 12)
    for namn, lista in (("val.jsonl", rader[:n_val]), ("train.jsonl", rader[n_val:])):
        with open(UT / namn, "w", encoding="utf-8") as f:
            for r in lista:
                f.write(json.dumps({"audio": r["audio"], "text": r["text"]}, ensure_ascii=False) + "\n")
    print(f"klart: {len(rader)} yttranden ({tot / 60:.1f} min), {bort} bortfiltrerade (inte Robin), "
          f"{n_val} till validering", flush=True)


if __name__ == "__main__":
    main()
