"""Röstens fart och kvalitet per inställning (research/stacken-under-huven-2026-12-06.md, steg 2: färre brussteg).

Låter den körande röstservern (8797, /say_stream?steg=&cfg=) säga samma meningar med olika brussteg och CFG, och mäter:
- första ljud och RTF (fart)
- röstlikhet: oberoende talarverifierare (microsoft/wavlm-base-plus-sv) mot Robins referensklipp (cosinus)
- ordfel: faster-whisper large-v3-turbo skriver ut ljudet, jämfört med texten (WER, lägre är bättre)

Proven sparas lokalt i twin/private/eval/rost_steg/ (gitignorerat) för blindtest.

  twin/gpu/.venv/Scripts/python.exe twin/eval/mat_rost.py [--steg 10,8,6,5,4] [--cfg 2.0]
"""
import argparse
import http.client
import json
import re
import struct
import time
from pathlib import Path

import numpy as np
import soundfile as sf

TWIN = Path(__file__).resolve().parents[1]
UT = TWIN / "private" / "eval" / "rost_steg"
REF = TWIN / "voice" / "ljud" / "referens_video.wav"
SR = 24000
MENINGAR = [
    ("en", "Everything runs locally on one graphics card at home, so nothing ever leaves the house."),
    ("en", "That little guy is a rubber duck, and honestly he might be my favourite colleague."),
    ("en", "Don't trust the face or the voice in a call. Agree on a code word beforehand instead."),
    ("en", "Robin is waiting for Qwen four, and then we'll rebuild the whole stack for lower latency."),
    ("sv", "Hej! Vad kul att du hörde av dig. Hur har du haft det idag?"),
    ("sv", "Jag kör allt lokalt på ett grafikkort hemma, så inget lämnar huset."),
    ("de", "Ich arbeite mit KI und Wirtschaft und baue meine eigenen Projekte."),
]


def say(text, steg, cfg, lora=None):
    c = http.client.HTTPConnection("127.0.0.1", 8797, timeout=120)
    t0 = time.perf_counter()
    c.request("POST", f"/say_stream?humor=neutral&steg={steg}&cfg={cfg}" + ("" if lora is None else f"&lora={lora}"),
              text.encode("utf-8"))
    r = c.getresponse()
    forsta, delar = None, []
    while len(h := r.read(4)) == 4:
        b = r.read(struct.unpack("<I", h)[0])
        forsta = forsta or time.perf_counter() - t0
        delar.append(np.frombuffer(b, np.int16))
    tid = time.perf_counter() - t0
    w = np.concatenate(delar).astype(np.float32) / 32768 if delar else np.zeros(1, np.float32)
    return w, forsta, tid / (len(w) / SR)


def norm_ord(t):
    return re.sub(r"[^\wåäöüß ]", " ", t.lower()).split()


def wer(ref, hyp):
    r, h = norm_ord(ref), norm_ord(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steg", default="10,8,6,5,4")
    ap.add_argument("--cfg", default="2.0")
    ap.add_argument("--varv", type=int, default=2, help="varv per mening för fartens median")
    ap.add_argument("--lora", default="", help="t.ex. 0,1: jämför basrösten och röst-LoRA:n (servern växlar)")
    a = ap.parse_args()
    UT.mkdir(parents=True, exist_ok=True)
    say("Warm up, please.", 10, 2.0)
    prov = []
    loror = [int(x) for x in a.lora.split(",")] if a.lora else [None]
    for lora in loror:
        for cfg in [float(x) for x in a.cfg.split(",")]:
            for steg in [int(x) for x in a.steg.split(",")]:
                say("Warm up, please.", steg, cfg, lora)
                for i, (sprak, text) in enumerate(MENINGAR):
                    fart = []
                    for v in range(a.varv):
                        w, f, rtf = say(text, steg, cfg, lora)
                        fart.append((f, rtf))
                    fil = UT / f"s{steg}_c{cfg}{'' if lora is None else f'_lora{lora}'}_{i}.wav"
                    sf.write(fil, w, SR)
                    prov.append({"steg": steg, "cfg": cfg, "lora": lora, "i": i, "sprak": sprak, "text": text,
                                 "fil": str(fil), "forsta": float(np.median([x[0] for x in fart])),
                                 "rtf": float(np.median([x[1] for x in fart]))})
                print(f"lora {lora} steg {steg} cfg {cfg}: genererat", flush=True)

    # bedömning (efter genereringen, så att den inte stör farten)
    import librosa
    import torch
    from faster_whisper import WhisperModel
    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().cuda()

    def emb(w16):
        x = fe(w16, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.no_grad():
            e = sv(**x).embeddings[0].cpu().numpy()
        return e / np.linalg.norm(e)
    ref16, _ = librosa.load(REF, sr=16000)
    ref_e = emb(ref16[: 16000 * 15])
    asr = WhisperModel("mobiuslabsgmbh/faster-whisper-large-v3-turbo", device="cuda", compute_type="float16")
    for p in prov:
        w16, _ = librosa.load(p["fil"], sr=16000)
        p["likhet"] = float(emb(w16) @ ref_e)
        segs, _ = asr.transcribe(w16, language=p["sprak"], beam_size=1)
        p["utskrift"] = " ".join(s.text for s in segs).strip()
        p["wer"] = wer(p["text"], p["utskrift"])
    print(f"\n{'lora':>4} {'steg':>4} {'cfg':>4} {'första':>7} {'RTF':>5} {'likhet':>7} {'sv-lik':>7} {'WER':>5} {'sv-WER':>6}")
    for lora in loror:
        for cfg in sorted({p["cfg"] for p in prov}):
            for steg in [int(x) for x in a.steg.split(",")]:
                g = [p for p in prov if p["steg"] == steg and p["cfg"] == cfg and p["lora"] == lora]
                sv = [p for p in g if p["sprak"] == "sv"]
                print(f"{str(lora):>4} {steg:>4} {cfg:>4} {np.median([p['forsta'] for p in g]):>7.3f} "
                      f"{np.median([p['rtf'] for p in g]):>5.3f} {np.mean([p['likhet'] for p in g]):>7.4f} "
                      f"{np.mean([p['likhet'] for p in sv]):>7.4f} {np.mean([p['wer'] for p in g]):>5.3f} "
                      f"{np.mean([p['wer'] for p in sv]):>6.3f}")
    (UT / "resultat.json").write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
