"""Experiment: ansiktets två sista stora delar snabbare (research/stacken-under-huven-2026-12-06.md, efter 5b).

  1. wav2vec2-villkoret (_wa) som CUDA-graf: formen är alltid densamma (12 rader ljud), men varje anrop var hundratals
     små kärnanrop från Python.
  2. Brusborttagningen: transformerns framåtsteg genom torch.compile (Triton slår ihop normering, adaLN, RoPE och
     elementvisa steg) innan den spelas in i samma CUDA-graf som förut.

Mäter tid och skillnad mot dagens väg (samma ljud, samma brus, samma KV-cache). Kräver att grafikkortet har plats
för en egen motor (stoppa röst och ansikte först).

  twin/gpu/.venv/Scripts/python.exe twin/avatarforcing/opt_brus.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402
import graf  # noqa: E402


def tid(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    n = am.CTX_F + am.BLOCK + 2 + am.LA_F
    rng = np.random.default_rng(0)
    ljud = (0.1 * rng.standard_normal(n * am.HOP) * np.sin(np.linspace(0, 60, n * am.HOP)) ** 2).astype(np.float32)

    with torch.no_grad():
        # ---- 1. wav2vec2 ----
        with m._ac():
            ref = m._wa(ljud, n).clone()
            t_wa = tid(lambda: m._wa(ljud, n))
        a = m.dp.wav2vec_preprocessor(ljud, sampling_rate=am.SR, return_tensors="pt").input_values[:, :n * am.HOP].cuda()
        g = graf.Inspelad(lambda x: m.G.audio_encoder.inference(x, seq_len=n), pool=m._graf_pool)
        ut = g(a).clone()
        t_g = tid(lambda: g(a.copy_(m.dp.wav2vec_preprocessor(ljud, sampling_rate=am.SR, return_tensors="pt")
                                    .input_values[:, :n * am.HOP])))
        t_g0 = tid(lambda: g(a))
        print(f"wav2vec2: idag {t_wa:.1f} ms, CUDA-graf {t_g:.1f} ms (med förbehandling), {t_g0:.1f} ms (bara GPU); "
              f"största skillnad {float((ut.float() - ref.float()).abs().max()):.4f} (värden ~{float(ref.float().abs().mean()):.3f})",
              flush=True)

        # ---- 2. brusborttagningen ----
        cond = m.villkor(ljud, None, None)
        b = m._brus_for()
        pc = cond[1]
        x_prev = m.idle_lat[:, :2].float()
        brus = torch.randn(1, am.BLOCK, x_prev.shape[-1], device="cuda", generator=torch.Generator("cuda").manual_seed(1))
        kv = [d for s, c in m.G.kv_cache for d in (s, c)]
        spar = [(d["k"].clone(), d["v"].clone()) for d in kv]

        def aterstall():
            for (k, v), d in zip(spar, kv):
                d["k"].copy_(k)
                d["v"].copy_(v)

        aterstall()
        ref_x = b.kor(x_prev, pc, 100, brus=brus).clone()
        t_b = tid(lambda: (aterstall(), b.kor(x_prev, pc, 100, brus=brus)))
        t_r = tid(aterstall)
        ftm = m.G.flow_transformer
        orig = ftm.forward_with_precomputed
        t0 = time.time()
        ftm.forward_with_precomputed = torch.compile(orig, dynamic=False, fullgraph=False)
        b2 = graf.Brus(m.G, m.G.denoising_step_list, m.r_s, m.a_cfg, m.u_cfg, am.BLOCK, 2, x_prev.shape[-1],
                       pool=m._graf_pool)
        aterstall()
        ny_x = b2.kor(x_prev, pc, 100, brus=brus).clone()
        print(f"kompilering + inspelning {time.time() - t0:.0f} s", flush=True)
        t_c = tid(lambda: (aterstall(), b2.kor(x_prev, pc, 100, brus=brus)))
        d = float((ny_x - ref_x).abs().max())
        print(f"brusborttagning: idag {t_b - t_r:.1f} ms, torch.compile i grafen {t_c - t_r:.1f} ms; största skillnad "
              f"{d:.4f} (latenter ~{float(ref_x.abs().mean()):.3f})", flush=True)


if __name__ == "__main__":
    main()
