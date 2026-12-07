"""Röstdata ur inspelningsstationens LLF-tagningar (twin/private/livelinkface/<dag>/<tagning>/<slate>_<take>_iPhone.mov).

Samma delning, talarverifiering och utskrift som forbered.py, men:
  - bara telefonens egen fil per tagning (en hängd inspelning kan ha hamnat i fel mapp och dubblerar ljud),
  - körs på processorn (tvillingen kan vara igång och ta grafikkortet),
  - skriver till twin/private/voice_lora_llf/ (llf.jsonl med källa per rad, test.jsonl = "Berätta ett minne",
    som hålls utanför träningen och används för att jämföra rösterna).
Den befintliga datan i twin/private/voice_lora/ rörs inte.

  twin/avatarforcing/.venv/Scripts/python.exe twin/voice/lora/llf_forbered.py [dagsmapp ...]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forbered as fb  # noqa: E402

fb.REF = Path("C:/Users/robin/Documents/robin/twin/voice/ljud/referens_video.wav")  # även från en arbetskopia

TWIN = Path(r"C:\Users\robin\Documents\robin\twin")
LLF = TWIN / "private" / "livelinkface"
UT = TWIN / "private" / "voice_lora_llf"
TEST = ("fritt_sv_minne",)


def las_mov(p):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(fb.SR), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def yttranden(w, min_s=fb.MIN_S, max_s=fb.MAX_S):
    """Som fb.yttranden, men tystnaden räknas mot brusgolvet: iPhonens ljud har bara ~20 dB mellan tal och brus, så
    fb.yttranden (35 dB under toppen) hittade inga pauser alls och fick allt som en enda för lång bit."""
    hop = int(0.01 * fb.SR)
    n = len(w) // hop
    db = 10 * np.log10(np.mean(w[:n * hop].reshape(n, hop) ** 2, 1) + 1e-12)
    tyst = db < np.percentile(db, 10) + 6
    # pauser = minst 0,2 s tystnad; talbitar mellan dem
    bitar, i = [], 0
    while i < n:
        if tyst[i]:
            i += 1
            continue
        j = i
        while j < n and not (tyst[j:j + 20].all() and j + 20 <= n):
            j += 1
        bitar.append((i, j))
        i = j + 20
    # slå ihop till min_s-max_s (paus < 0,6 s), för långa delas på tystaste stället
    ut, a, b = [], None, None
    for s, e in bitar:
        if a is None:
            a, b = s, e
        elif (e - a) * 0.01 <= max_s and (s - b) * 0.01 < 0.6:
            b = e
        else:
            ut.append((a, b))
            a, b = s, e
    if a is not None:
        ut.append((a, b))
    delat = []
    for a, b in ut:
        while (b - a) * 0.01 > max_s:
            k = a + int(min_s * 100) + int(np.argmin(db[a + int(min_s * 100):a + int(max_s * 100)]))
            delat.append((a, k))
            a = k
        delat.append((a, b))
    return [(max(0, a * hop - int(0.1 * fb.SR)), min(len(w), b * hop + int(0.15 * fb.SR)))
            for a, b in delat if (b - a) * 0.01 >= min_s]


def tagningar(dagar):
    for dag in dagar:
        for d in sorted(p for p in dag.iterdir() if (p / "info.json").exists()):
            slate, nr = d.name.rsplit("_", 1)
            f = d / f"{slate}_{int(nr)}_iPhone.mov"
            if f.exists():
                yield slate, d.name, f


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(16)
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from transformers import AutoFeatureExtractor, WavLMForXVector
    dagar = [Path(a) for a in sys.argv[1:]] or [LLF / "2026-12-07"]
    (UT / "ljud").mkdir(parents=True, exist_ok=True)
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()

    def emb(w):
        with torch.no_grad():
            e = sv(**fe(w, sampling_rate=fb.SR, return_tensors="pt")).embeddings[0].numpy()
        return e / np.linalg.norm(e)
    ref_e = emb(fb.las(fb.REF))
    path = snapshot_download("KBLab/kb-whisper-large", allow_patterns=["config.json", "preprocessor_config.json",
                             "model.bin", "tokenizer.json", "vocabulary.json"], local_files_only=True)
    asr = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=16)
    rader, bort = [], 0
    for slate, tagning, f in tagningar(dagar):
        w = las_mov(f)
        n0 = len(rader)
        for i, (a, b) in enumerate(yttranden(w)):
            bit = w[a:b]
            lik = float(emb(bit) @ ref_e)
            if lik < fb.LIKHET_MIN:
                bort += 1
                continue
            segs, _ = asr.transcribe(bit, language="sv", beam_size=5, vad_filter=False)
            text = " ".join(s.text.strip() for s in segs).strip()
            if len(text.split()) < 3:
                continue
            fil = UT / "ljud" / f"llf_{tagning}_{i:03d}.wav"
            sf.write(fil, bit, fb.SR)
            rader.append({"audio": str(fil), "text": text, "kalla": "llf", "slate": slate, "tagning": tagning,
                          "likhet": round(lik, 3), "s": round(len(bit) / fb.SR, 2)})
        print(f"{tagning}: {len(rader) - n0} yttranden, totalt {sum(r['s'] for r in rader) / 60:.1f} min", flush=True)
    test = [r for r in rader if r["slate"].startswith(TEST)]
    llf = [r for r in rader if not r["slate"].startswith(TEST)]
    for namn, lista in (("llf.jsonl", llf), ("test.jsonl", test)):
        with open(UT / namn, "w", encoding="utf-8") as fh:
            for r in lista:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"klart: {len(llf)} yttranden till träning ({sum(r['s'] for r in llf) / 60:.1f} min), {len(test)} till test, "
          f"{bort} bortfiltrerade (likhet < {fb.LIKHET_MIN})", flush=True)


if __name__ == "__main__":
    main()
