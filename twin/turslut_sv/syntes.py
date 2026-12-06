"""Ljud för en svensk Smart Turn: repliker (texter.py) upplästa av VoxCPM2 med röster skapade ur en beskrivning
(röstdesign: "(beskrivning)text", ingen riktig persons röst), och märkta som klara eller inte klara turer:

  hel   hela repliken                                        -> klar (1)
  kap   samma ljud avklippt vid en ordgräns mitt i            -> inte klar (0): tonfallet är på riktigt "fortsätter",
        (inte en avhuggen text som rösten läser med avslutande tonfall)
  eh    början av repliken + utfyllnad ("eh...", "alltså...") -> inte klar (0)

Rösten körs i den gemensamma processen (8797, /say?roll=slump&lora=0: utan Robins röst-LoRA). Ordgränserna från
KB-Whisper large. Ut: twin/private/turslut_sv/ljud/*.wav (16 kHz) och prov.jsonl.

  twin/gpu/.venv/Scripts/python.exe twin/turslut_sv/syntes.py
"""
import http.client
import io
import json
import random
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch  # noqa: F401 - laddar cuBLAS-DLL:erna som faster-whisper (CTranslate2) behöver

UT = Path(__file__).resolve().parents[1] / "private" / "turslut_sv"
SR = 16000
KON = ["A man", "A woman", "A young man", "A young woman", "An older man", "An older woman", "A teenage boy",
       "A teenage girl", "A middle-aged man", "A middle-aged woman"]
ROST = ["with a deep voice", "with a bright voice", "with a soft voice", "with a raspy voice", "with a warm voice",
        "with a nasal voice", "with a clear voice", "with a husky voice", "with a thin voice", "with a full voice"]
SATT = ["speaking calmly", "speaking quickly", "speaking slowly", "speaking cheerfully", "speaking tiredly",
        "speaking casually", "speaking thoughtfully", "speaking a bit hesitantly", "speaking energetically",
        "speaking quietly"]
UTFYLLNAD = [", eh...", ", ehm...", ", alltså...", ", liksom...", " och...", " men...", ", eh, så att...", ", typ...",
             " eller...", ", hur ska jag säga..."]


def say(text: str) -> np.ndarray:
    c = http.client.HTTPConnection("127.0.0.1", 8797, timeout=120)
    c.request("POST", "/say?roll=slump&lora=0", text.encode("utf-8"))
    w, sr = sf.read(io.BytesIO(c.getresponse().read()), dtype="float32")
    return librosa.resample(w, orig_sr=sr, target_sr=SR)


def tal_slut(w: np.ndarray, troskel: float = 0.02) -> int:
    h = SR // 100
    r = np.sqrt(np.convolve(w ** 2, np.ones(h) / h, "same"))
    i = np.flatnonzero(r > troskel)
    return int(i[-1]) + 1 if len(i) else len(w)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    (UT / "ljud").mkdir(parents=True, exist_ok=True)
    asr = WhisperModel(snapshot_download("KBLab/kb-whisper-large", allow_patterns=[
        "config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.json"],
        local_files_only=True), device="cuda", compute_type="int8_float16")
    texter = [json.loads(r) for r in open(UT / "texter.jsonl", encoding="utf-8")]
    texter = texter[: int(sys.argv[1])] if sys.argv[1:] else texter
    klara = UT / "prov.jsonl"
    gjorda = {json.loads(r)["id"] for r in open(klara, encoding="utf-8")} if klara.exists() else set()
    rng = random.Random(0)
    with open(klara, "a", encoding="utf-8") as f:
        for i, t in enumerate(texter):
            rid = f"s{i:05d}"
            besk = f"{rng.choice(KON)} {rng.choice(ROST)}, {rng.choice(SATT)}"
            del_ = "val" if rng.random() < 0.06 else "train"
            eh = rng.random() < 0.2 and len(t["text"].split()) >= 4
            if rid in gjorda:
                continue
            w = say(f"({besk}){t['text']}")
            w = w[: tal_slut(w)]
            if len(w) < 0.4 * SR:
                continue
            rader = []
            sf.write(UT / "ljud" / f"{rid}_hel.wav", w, SR)
            rader.append({"fil": f"{rid}_hel.wav", "etikett": 1, "typ": "hel"})
            # avklippt vid en ordgräns som inte avslutar en mening
            segs, _ = asr.transcribe(w, language="sv", beam_size=1, word_timestamps=True, vad_filter=False)
            ord_ = [o for s in segs for o in (s.words or [])]
            gransar = [o.end for o in ord_[:-1] if not re.search(r"[.!?]$", o.word.strip()) and 0.3 < o.end < len(w) / SR - 0.4]
            if gransar:
                slut = int(rng.choice(gransar) * SR) + int(0.03 * SR)
                k = w[:slut].copy()
                k[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))
                sf.write(UT / "ljud" / f"{rid}_kap.wav", k, SR)
                rader.append({"fil": f"{rid}_kap.wav", "etikett": 0, "typ": "kap"})
            if eh:
                ordlista = t["text"].rstrip(".!?").split()
                n = rng.randint(2, max(2, len(ordlista) - 1))
                e = say(f"({besk})" + " ".join(ordlista[:n]).rstrip(",") + rng.choice(UTFYLLNAD))
                e = e[: tal_slut(e)]
                if len(e) > 0.4 * SR:
                    sf.write(UT / "ljud" / f"{rid}_eh.wav", e, SR)
                    rader.append({"fil": f"{rid}_eh.wav", "etikett": 0, "typ": "eh"})
            for r in rader:
                f.write(json.dumps({"id": rid, **r, "text": t["text"], "rost": besk, "del": del_}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(texter)}", flush=True)
    c = http.client.HTTPConnection("127.0.0.1", 8797, timeout=60)  # Robins röst-LoRA på igen
    c.request("POST", "/say?lora=1", "Hej.".encode("utf-8"))
    c.getresponse().read()


if __name__ == "__main__":
    main()
