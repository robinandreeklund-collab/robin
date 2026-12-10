r"""Tid och grafikminne för rösten i en egen process, utan server. Kör en gång per väg, med kortet ledigt:

  $env:VOX_SNABB='0'; twin\gpu\.venv\Scripts\python.exe twin\eval\mat_vox_snabb.py ut\fore
  $env:VOX_SNABB='1'; twin\gpu\.venv\Scripts\python.exe twin\eval\mat_vox_snabb.py ut\efter

VOX_LJUD och VOX_LORA pekar ut Robins klipp och röst-LoRA när skriptet körs från en annan arbetskopia.
Klippen är Robins röst: lägg dem i en gitignorerad mapp.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.stdout.reconfigure(encoding="utf-8")
VOICE = Path(__file__).resolve().parent.parent / "voice"
sys.path.insert(0, str(VOICE))
MENINGAR = [("neutral", "Hej! Vad kul att du hörde av dig. Hur har du haft det idag?"),
            ("neutral", "Jag kör allt lokalt på ett grafikkort hemma, så inget lämnar huset."),
            ("neutral", "Ja, det kan vi göra. Ska jag lägga in det i kalendern till på torsdag klockan tre?"),
            ("glad", "Men vad roligt! Det här har jag verkligen sett fram emot."),
            ("bestamd", "Nej, nu räcker det. Först läxan, sedan får du spela."),
            ("neutral", "Everything runs locally on one graphics card at home, so nothing ever leaves the house."),
            ("neutral", "Honestly, the hardest bug was a timeout nobody noticed for a whole week."),
            ("glad", "That little guy is a rubber duck, and he might be my favourite colleague!")]


def main():
    ut = Path(sys.argv[1])
    ut.mkdir(parents=True, exist_ok=True)
    import voice_server_vox as vs
    t = time.time()
    vs.ladda()
    for h in ("neutral", "glad", "bestamd", "neutral"):
        for _ in vs.tala("Hej, nu är jag igång och redo att prata.", h):
            pass
    start = time.time() - t
    torch.cuda.empty_cache()
    vila = torch.cuda.memory_reserved() / 2**30  # det som tas från hjärnan när rösten vilar
    torch.cuda.reset_peak_memory_stats()
    ra, forsta, rtf, bitar = [], [], [], []
    for varv in range(5):
        for i, (h, text) in enumerate(MENINGAR, 1):
            torch.manual_seed(100 * varv + i)
            torch.cuda.synchronize()
            # råa strömmen: första ljudbiten ur modellen, före tystnadsklippningen (som beror på vad rösten säger)
            kw = dict(prompt_wav_path=vs.prompt_ref(), prompt_text=vs.REF_TEXT, reference_wav_path=vs.ref_for(h))
            t0 = time.perf_counter()
            g = vs._strom(text, kw)
            with torch.no_grad():
                next(g)
                ra.append(time.perf_counter() - t0)
                t1, n = time.perf_counter(), 0
                for _ in g:
                    n += 1
            bitar.append((time.perf_counter() - t1) / max(1, n))
            torch.manual_seed(100 * varv + i)
            t0, delar, f = time.perf_counter(), [], None
            for w in vs.tala(text, h):
                f = f or time.perf_counter() - t0
                delar.append(w)
            w = np.concatenate(delar)
            forsta.append(f)
            rtf.append((time.perf_counter() - t0) / (len(w) / vs.SR_UT))
            sf.write(ut / f"{i}_{varv}.wav", w, vs.SR_UT)

    def ms(x):
        return {"median": round(float(np.median(x)) * 1000, 1), "p95": round(float(np.percentile(x, 95)) * 1000, 1)}
    r = {"snabb": os.environ.get("VOX_SNABB", "0"), "uppstart_s": round(start), "modellens_forsta_bit_ms": ms(ra),
         "per_ljudbit_ms": ms(bitar), "forsta_ljud_ms": ms(forsta), "rtf_median": round(float(np.median(rtf)), 3),
         "minne_i_vila_gb": round(vila, 2), "minne_som_mest_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
         "minne_reserverat_gb": round(torch.cuda.memory_reserved() / 2**30, 2)}
    print(json.dumps(r, ensure_ascii=False, indent=1))
    (ut / "matning.json").write_text(json.dumps(r, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
