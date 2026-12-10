r"""Uttalet hos en eller flera röst-LoRA:n: 40 meningar som inte finns i träningen, flera frön var, genom tvillingens egen väg.

  twin\gpu\.venv\Scripts\python.exe twin\eval\prov_uttal.py <utmapp> <frön> namn=<lora-mapp> [namn=<lora-mapp> ...]

Efter mappen: @0.5 = LoRA:n i halv styrka, +mellanslag = mellanslag mellan referensens text och den nya.

Två taligenkännare (KB-Whisper och Whisper turbo) skriver ut varje klipp. Ett ord räknas som fel bara om båda missar det
bättre alternativet, alltså den lägsta av de två: en ensam igenkännare stavar "läxan" som "läksan". VOX_STEG m.m. gäller.
Klippen är Robins röst: lägg dem i en gitignorerad mapp.
"""
import json
import os
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

TWIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TWIN / "voice"), str(TWIN / "eval")]
M = [("neutral", "sv", t) for t in (
    "Ja, det låter bra.", "Nej, det tror jag inte.", "Jo, men det stämmer nog.", "Men hallå, vad gör du här?", "Okej, vi kör på det.",
    "Då ses vi klockan halv sju.", "Jag vet faktiskt inte.", "Det var en bra fråga.", "Vi kan ta det i morgon i stället.",
    "Hur gick det i skolan i dag?", "Så kan man också göra.", "Och sedan då, vad hände?", "Kan du hjälpa mig med en sak?",
    "Jag brukar cykla till jobbet när det är fint väder.", "Den är ganska dyr, men den håller länge.",
    "Har du ätit frukost än?", "Du får gärna höra av dig igen.", "Aha, nu förstår jag vad du menar.", "Tack, det var snällt sagt.",
    "Egentligen skulle jag ha börjat tidigare.", "Vänta lite, jag måste tänka.", "Absolut, det fixar vi.",
    "Det regnade hela helgen, så vi stannade inne.", "Min dator räknar fram både rösten och bilden.",
    "Precis, och det är det som är så roligt.", "Hm, det beror på hur man ser det.")] + [
    ("glad", "sv", t) for t in ("Ja, äntligen fungerar det!", "Vad kul, det måste vi fira!", "Haha, det hade jag inte väntat mig.",
                                "Grattis, det var riktigt bra jobbat!")] + [
    ("bestamd", "sv", t) for t in ("Nej, nu är det läggdags.", "Stopp, så gör vi inte här hemma.", "Först städar du rummet.")] + [
    ("neutral", "en", t) for t in ("Yes, that sounds good to me.", "Well, it depends on the weather.", "I have no idea, to be honest.",
                                   "So what did you do next?", "We can talk about it tomorrow.", "Thanks, I really appreciate it.",
                                   "The kids built a huge castle in the sand.")]


def lika(t):
    """Samma ord i olika skrivsätt ska inte räknas som fel."""
    t = " ".join(re.sub(r"[^\w ]", " ", t.lower()).split())
    for a, b in (("i morgon", "imorgon"), ("i stället", "istället"), ("i dag", "idag"), ("sedan", "sen"), ("okej", "ok"), ("hmm", "hm")):
        t = re.sub(rf"\b{a}\b", b, t)
    return t


def ord_(t):
    return lika(t).split()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("VOX_LORA_STYRKA", "1")  # styrkan anges per röst med @
    if len(sys.argv) > 4:
        os.environ["VOX_INT8"] = "0"  # LoRA:n kan bara bytas i de vanliga vikterna
    import voice_server_vox as vs
    from mat_rost import wer
    ut, fron = Path(sys.argv[1]), int(sys.argv[2])
    roster = dict(a.split("=", 1) for a in sys.argv[3:])
    val = {n: (re.sub(r"(@[\d.]+)?(\+mellanslag)?$", "", d), float((re.findall(r"@([\d.]+)", d) or [1])[0]), d.endswith("+mellanslag"))
           for n, d in roster.items()}
    klipp = {}

    def skala(s):
        with torch.no_grad():
            for w, orig, ny in vs._LORA if s != 1 else []:
                w.data.copy_((orig.float() + s * (ny.float() - orig.float())).to(w.dtype))
    vs.LORA_DIR = Path(next(iter(val.values()))[0])
    vs.ladda()
    for i, (namn, (d, s, mellan)) in enumerate(val.items()):
        if i:
            vs.satt_lora(False)
            vs._LORA.clear()
            vs.LORA_DIR = Path(d)
            vs.las_lora(vs.M)
        skala(s)
        vs.SNABB.glom()
        (ut / namn).mkdir(parents=True, exist_ok=True)
        for f in range(fron):
            for j, (h, _, t) in enumerate(M):
                torch.manual_seed(int(os.environ.get("PROV_FRO", "7000")) + f)
                b = list(vs.tala(" " * mellan + t, h))
                w = np.concatenate(b) if b else np.zeros(4800, np.float32)
                klipp[namn, j, f] = w
                sf.write(ut / namn / f"{j:02d}_{f}.wav", w, vs.SR_UT)
        print(namn, "klar", flush=True)
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from transformers import AutoFeatureExtractor, WavLMForXVector
    kb = WhisperModel(snapshot_download("KBLab/kb-whisper-large", local_files_only=True, allow_patterns=[
        "config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.json"]), device="cuda", compute_type="int8_float16")
    tb = WhisperModel("mobiuslabsgmbh/faster-whisper-large-v3-turbo", device="cuda", compute_type="float16", local_files_only=True)
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().cuda()

    def emb(x):
        with torch.no_grad():
            e = sv(**fe(x, sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings[0].cpu().numpy()
        return e / np.linalg.norm(e)
    ref = emb(librosa.load(str(vs.REF), sr=16000)[0])
    rader, res = [], {}
    for (namn, j, f), w in klipp.items():
        _, sprak, t = M[j]
        x = np.pad(librosa.resample(w, orig_sr=vs.SR_UT, target_sr=16000), 3200)
        h = [" ".join(s.text.strip() for s in a.transcribe(x, language=sprak, beam_size=5, condition_on_previous_text=False)[0])
             for a in ((kb, tb) if sprak == "sv" else (tb,))]
        fel = [wer(lika(t), lika(y)) for y in h]
        rader.append(dict(rost=namn, mening=j, fro=f, text=t, hort=h, fel=min(fel), s=len(w) / vs.SR_UT,
                          start=any(ord_(y)[:1] == ord_(t)[:1] for y in h), slut=any(ord_(y)[-1:] == ord_(t)[-1:] for y in h),
                          likhet=float(emb(x) @ ref)))
    for namn in roster:
        r = [x for x in rader if x["rost"] == namn]
        res[namn] = dict(antal=len(r), ordfel=round(100 * float(np.mean([x["fel"] for x in r])), 2),
                         forsta_fel=sum(not x["start"] for x in r), sista_fel=sum(not x["slut"] for x in r),
                         obegripliga=sum(x["fel"] >= 0.6 for x in r), felfria=sum(x["fel"] == 0 for x in r),
                         likhet=round(float(np.mean([x["likhet"] for x in r])), 4), langd=round(float(np.mean([x["s"] for x in r])), 2))
        print(namn, res[namn], flush=True)
    (ut / "prov.json").write_text(json.dumps({"resultat": res, "rader": rader}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
