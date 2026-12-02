"""Grafvägen (graf.py) mot originalvägen: samma ljud, samma brus, sex block i följd. Skillnaden ska vara liten (bf16)
och inte växa block för block. Mäter också tiden, med och utan språkmodellen igång (BELASTA=1).

  .venv\\Scripts\\python.exe prova_graf.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402
import lora  # noqa: E402


def main():
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    rng = np.random.default_rng(1)
    t = np.arange(16000 * 4) / 16000
    buf = (np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) * 0.3 + rng.standard_normal(len(t)) * 0.02).astype(np.float32)
    D = m.idle_lat.shape[-1]
    lora.SKALA[0] = am.STIL
    m.G.denoising_step_list = m.steg_tal
    res = {}
    for vag in ("original", "original2", "eager", "graf"):
        am.GRAF = vag in ("graf", "eager")
        x = torch.zeros(1, am.CLIP, D, device="cuda")
        out = []
        with torch.no_grad(), m._ac():
            m.init_cache(x)
            pos = am.CLIP
            for b in range(6):
                k = b * am.BLOCK
                win = m.fonster(buf, k, False)
                cond = m.villkor(win, None, None)
                torch.manual_seed(100 + b)
                if vag.startswith("original"):
                    y = m.denoise(x[:, -2:], cond, pos - 2)
                else:
                    brus = torch.randn(1, am.BLOCK, D, device="cuda")
                    y = m._brus_for(D).kor(x[:, -2:], cond[1], pos - 2, brus=brus, eager=vag == "eager")
                x = torch.cat([x, y[:, -am.BLOCK:]], 1)[:, -am.CLIP:]
                out.append(y[:, -am.BLOCK:].float())
                pos += am.BLOCK
        res[vag] = torch.cat(out, 1)
    skala = res["original"].abs().mean()
    for a, b in (("original", "original2"), ("original", "eager"), ("eager", "graf"), ("original", "graf")):
        d = (res[a] - res[b]).abs()
        print(f"{a:9s} mot {b:9s}:", [round(float(d[:, i * 10:(i + 1) * 10].mean() / skala), 4) for i in range(6)])
    if os.environ.get("BARA_LIKHET"):
        return
    # tid
    for vag in ("original", "graf"):
        am.GRAF = vag == "graf"
        x = torch.zeros(1, am.CLIP, D, device="cuda")
        with torch.no_grad(), m._ac():
            m.init_cache(x)
            pos = am.CLIP
            win = m.fonster(buf, 0, False)
            ts = []
            for b in range(40):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                cond = m.villkor(win, None, None)
                y = m.denoise(x[:, -2:], cond, pos - 2)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
                x = torch.cat([x, y[:, -am.BLOCK:]], 1)[:, -am.CLIP:]
                pos += am.BLOCK
                if pos + am.BLOCK + 2 > am.MAXPOS:
                    m.init_cache(x[:, -am.CLIP:])
                    pos = am.CLIP
        ts = np.array(ts[5:]) * 1000
        print(f"{vag:9s} villkor+brus: median {np.median(ts):6.1f} ms, 90% {np.percentile(ts, 90):6.1f} ms, max {ts.max():6.1f} ms"
              + ("  (med språkmodellen)" if os.environ.get("BELASTA") else ""), flush=True)


if __name__ == "__main__":
    if os.environ.get("BELASTA"):
        import json
        import threading
        import urllib.request

        def last():
            while True:
                try:
                    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1234/v1/chat/completions", data=json.dumps(
                        {"model": "robin-hjarna", "messages": [{"role": "user", "content": "Skriv en lång berättelse om en skog."}],
                         "max_tokens": 600, "stream": True}).encode(), headers={"Content-Type": "application/json"}), timeout=120)
                    for _ in r:
                        pass
                except Exception as e:  # noqa: BLE001
                    print("belastning:", e, flush=True)
                    time.sleep(1)
        threading.Thread(target=last, daemon=True).start()
    main()
