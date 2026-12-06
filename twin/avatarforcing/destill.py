"""Destillering av Avatar Forcings brusborttagning (research/stacken-under-huven-2026-12-06.md, "ändra modellen", punkt 1).

Läraren: modellen som den kör idag, 8 steg (tal) / 3 steg (lyssnande) med vägledning i tre varianter (inget ljud,
ljud, användare) per steg. Eleven: samma modell plus en liten LoRA (DLinear) som gör samma block i K steg och en
variant (allt villkor på en gång), med en egen KV-cache i batch 1.

Träningen kör riktiga strömmar (Session.step, samma kod som appen) och hakar i tre ställen: villkoret (ljud,
användare och rörelse sparas), init_cache (elevens cache börjar som lärarens ljudvariant) och denoise (läraren räknar
med ett givet brus, eleven får samma brus och historik och tränas mot lärarens block; elevens cache uppdateras sedan
med lärarens resultat, så att båda följer samma bana). Avkodningen till bilder hoppas över.

Ljud: Robins egna intervjuturer (tal) och röster ur beskrivningar (turslut_sv: tal och det tvillingen lyssnar på).
Mätklippen (private/eval/ljud) är validering och används aldrig i träningen.

  twin/gpu/.venv/Scripts/python.exe twin/avatarforcing/destill.py [--k 2] [--steg 3000] [--r 32]
Ut: private/destill/elev_k{K}.pt (bästa) och logg.
"""
import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402
import graf  # noqa: E402
import lora  # noqa: E402

UT = HERE / "private" / "destill"
TWIN = HERE.parent


class DLinear(nn.Module):
    """Elevens LoRA ovanpå ett linjärt lager (som i sin tur kan vara ansiktets LoRALinear). Bara på när PA[0]."""
    PA = [False]

    def __init__(self, base: nn.Module, r: int, alpha: float):
        super().__init__()
        self.base = base
        w = base.weight
        self.A = nn.Linear(w.shape[1], r, bias=False, device=w.device)
        self.B = nn.Linear(r, w.shape[0], bias=False, device=w.device)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if not DLinear.PA[0]:
            return y
        return y + self.B(self.A(x.to(self.A.weight.dtype))).to(y.dtype) * self.scale


def lagg_till(tr: nn.Module, r: int, alpha: float) -> list:
    params = []
    for block in tr.blocks:
        for parent in list(block.modules()):
            if isinstance(parent, (DLinear, lora.LoRALinear)):
                continue
            for namn, barn in list(parent.named_children()):
                if namn in lora.MAL and isinstance(barn, (nn.Linear, lora.LoRALinear)):
                    ny = DLinear(barn, r, alpha)
                    setattr(parent, namn, ny)
                    params += [ny.A.weight, ny.B.weight]
    return params


def dl_tillstand(tr: nn.Module) -> dict:
    return {n: (mod.A.weight.detach().cpu(), mod.B.weight.detach().cpu()) for n, mod in tr.named_modules()
            if isinstance(mod, DLinear)}


def dl_ladda(tr: nn.Module, sd: dict):
    for n, mod in tr.named_modules():
        if isinstance(mod, DLinear):
            a, b = sd[n]
            mod.A.weight.data.copy_(a)
            mod.B.weight.data.copy_(b)


class Elev:
    """K steg, en variant, batch 1, egen KV-cache."""

    def __init__(self, m, steg: list):
        G = m.G
        self.m, self.G, self.ftm = m, G, G.flow_transformer
        tbl = G.scheduler.timesteps.detach().double().cpu()
        sig = G.scheduler.sigmas.detach().double().cpu()

        def sigma(t):
            return 0.0 if t == 0 else float(sig[(tbl - t).abs().argmin()])
        ts = list(steg) + [0.0]
        self.plan = [(i, sigma(ts[i]), sigma(ts[i + 1])) for i in range(len(steg))]
        B, ctx = am.BLOCK, 2
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.pw = self.ftm.compute_wr_embedded(wr=m.r_s, seq_len=B + ctx, train=False)
            self.pa = self.ftm.precompute_timestep_adaLN(timestep_list=list(steg), batch_size=1, seq_len=B,
                                                         context_len=ctx, device=m.r_s.device)
            t0 = self.ftm.t_embedder(torch.zeros(B + ctx, device=m.r_s.device)).unflatten(0, (1, B + ctx))
            self.pa0 = (self.ftm.adaLN_modulation(t0).chunk(6, dim=-1), t0,
                        self.ftm.final_layer.adaLN_modulation(t0).chunk(2, dim=-1))
        self.cache = [({"k": s["k"][1:2].clone(), "v": s["v"][1:2].clone()},
                       {"k": c["k"][1:2].clone(), "v": c["v"][1:2].clone()}) for s, c in G.kv_cache]
        self.freq_src = next(mm.freqs_cis for mm in self.ftm.modules()
                             if hasattr(mm, "freqs_cis") and torch.is_tensor(mm.freqs_cis))

    def fran_larare(self):
        """Cachen = lärarens ljudvariant (efter init_cache, då ljudet är tyst i alla varianter)."""
        for (s, c), (S, C) in zip(self.cache, self.G.kv_cache):
            s["k"].copy_(S["k"][1:2]); s["v"].copy_(S["v"][1:2])
            c["k"].copy_(C["k"][1:2]); c["v"].copy_(C["v"][1:2])

    def villkor(self, a, u, mo):
        return self.ftm.compute_condition(wa=a, wa_user=u, motion_user=mo, train=False)

    def _rope(self, start_pos):
        graf._FAST.update(aktiv=True, buf=self.freq_src[start_pos:start_pos + am.BLOCK + 2])

    def kor(self, x_prev, pc, start_pos, noise):
        self._rope(start_pos)
        DLinear.PA[0] = True
        try:
            x_t = torch.cat([x_prev, noise], 1)
            for i, st, stp in self.plan:
                v = self.ftm.forward_with_precomputed(x=x_t, precomputed_c=pc, precomputed_adaLN=self.pa[i],
                                                      precomputed_wr=self.pw, start_pos=0, kv_cache_list=self.cache,
                                                      update_kv_cache=False)
                vt = v.float()[:, 2:]
                ny = x_t[:, 2:].float()
                x0 = ny - st * vt
                r = stp / st
                ny = r * ny + ((1.0 - stp) - r * (1.0 - st)) * x0
                x_t = torch.cat([x_t[:, :2], ny.to(x_t.dtype)], 1)
            return x_t
        finally:
            DLinear.PA[0] = False
            graf._FAST["aktiv"] = False

    @torch.no_grad()
    def uppdatera(self, x, pc, start_pos):
        self._rope(start_pos)
        DLinear.PA[0] = True
        try:
            self.ftm.forward_with_precomputed(x=x, precomputed_c=pc, precomputed_adaLN=self.pa0, precomputed_wr=self.pw,
                                              start_pos=0, kv_cache_list=self.cache, update_kv_cache=True)
        finally:
            DLinear.PA[0] = False
            graf._FAST["aktiv"] = False


def pcm24(x: np.ndarray, sr: int) -> bytes:
    y = resample_poly(x, 24000, sr) if sr != 24000 else x
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


def las(f):
    x, sr = sf.read(f, dtype="float32")
    return (x if x.ndim == 1 else x.mean(1)), sr


def main():  # noqa: C901
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--steg", type=int, default=3000)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ack", type=int, default=4, help="block per optimeringssteg")
    ap.add_argument("--lyssna", type=float, default=0.3, help="andel lyssnarklipp")
    a = ap.parse_args()
    UT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = random.Random(0)

    robin = sorted(glob.glob(str(TWIN / "voice" / "samtal" / "*" / "*.wav")))
    syntes = sorted(glob.glob(str(TWIN / "private" / "turslut_sv" / "ljud" / "*_hel.wav")))
    val = sorted(glob.glob(str(TWIN / "private" / "eval" / "ljud" / "*.wav")))
    print(f"ljud: {len(robin)} Robin, {len(syntes)} syntes, {len(val)} validering", flush=True)

    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    G, ftm = m.G, m.G.flow_transformer
    m.decode = lambda *args, **kw: [None] * am.BLOCK  # bilderna behövs inte
    tal = [float(t) for t in np.linspace(1000, 0, a.k + 1)[:-1]]
    params = lagg_till(ftm, a.r, float(a.r))
    for p in params:
        p.requires_grad_(True)
    print(f"elev: {a.k} steg {tal}, LoRA r={a.r}, {sum(p.numel() for p in params) / 1e6:.1f} M parametrar", flush=True)
    elev = Elev(m, tal)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.5 + 0.5 * math.cos(math.pi * min(1.0, s / a.steg))))

    st = {"traning": True, "forl": [], "n": 0, "steg": 0, "senast": None}
    orig_init = m.init_cache

    def init_hook(lat50):
        orig_init(lat50)
        elev.fran_larare()
    m.init_cache = init_hook

    n12 = am.CTX_F + am.BLOCK + 2 + am.LA_F

    def villkor_hook(aw, uw, mo):
        aa = m.tyst12 if aw is None else m._wa(aw, n12)[:, am.CTX_F:am.CTX_F + am.BLOCK + 2]
        uu = m.tyst12 if uw is None else m._wa(uw, n12)[:, am.CTX_F:am.CTX_F + am.BLOCK + 2]
        mm = m.still_motion if mo is None else mo
        st["senast"] = (aa, uu, mm)
        return ("graf", m._brus_for().villkor(aa, uu, mm))
    m.villkor = villkor_hook

    def denoise_hook(x_prev2, cond, start_pos):
        noise = torch.randn(1, am.BLOCK, x_prev2.shape[-1], device="cuda")
        x_l = m._brus_for(x_prev2.shape[-1]).kor(x_prev2, cond[1], start_pos, brus=noise)
        aa, uu, mm = st["senast"]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            pc = elev.villkor(aa, uu, mm)
        if st["traning"]:
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                x_e = elev.kor(x_prev2.detach(), pc.detach(), start_pos, noise)
                loss = torch.nn.functional.mse_loss(x_e[:, 2:].float(), x_l[:, 2:].float())
                (loss / a.ack).backward()
            st["n"] += 1
            if st["n"] % a.ack == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                st["steg"] += 1
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                x_e = elev.kor(x_prev2, pc, start_pos, noise)
            loss = torch.nn.functional.mse_loss(x_e[:, 2:].float(), x_l[:, 2:].float())
        st["forl"].append(float(loss))
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            elev.uppdatera(x_l.to(x_prev2.dtype), pc, start_pos)
        return x_l
    m.denoise = denoise_hook

    def kor_klipp(pcm: bytes, lyssna: bool):
        s = am.Session(m, 0)
        s.lagg_ljud(pcm, "user" if lyssna else "avatar")
        with torch.no_grad():
            s.step(True, lyssna=lyssna)

    def ihop(filer, mal_s=12.0):
        delar, tot = [], 0.0
        while tot < mal_s:
            x, sr = las(rng.choice(filer))
            x = resample_poly(x, 16000, sr) if sr != 16000 else x
            delar += [x, np.zeros(int(16000 * rng.uniform(0.1, 0.6)), np.float32)]
            tot += len(x) / 16000
        return pcm24(np.concatenate(delar), 16000)

    val_pcm = [pcm24(*las(f)) for f in val]

    def validera():
        torch.manual_seed(123)  # samma brus varje gång: valideringen jämförbar mellan steg
        st["traning"] = False
        st["forl"] = []
        for p in val_pcm:
            kor_klipp(p, False)
        v = float(np.mean(st["forl"]))
        st["traning"] = True
        st["forl"] = []
        torch.manual_seed(1000 + st["steg"])
        return v

    # utgångsläge: K steg utan elevens LoRA (B = 0 vid start)
    v0 = validera()
    print(f"validering före träning (bara {a.k} steg): {v0:.5f}", flush=True)
    bast, logg, t0, nasta = v0, [{"steg": 0, "val": v0}], time.time(), 250
    while st["steg"] < a.steg:
        lyssna = rng.random() < a.lyssna
        filer = syntes if (lyssna or rng.random() < 0.4) else robin
        kor_klipp(ihop(filer), lyssna)
        if st["steg"] >= nasta or st["steg"] >= a.steg:
            nasta += 250
            tr = float(np.mean(st["forl"])) if st["forl"] else float("nan")
            v = validera()
            logg.append({"steg": st["steg"], "val": v, "trana": tr, "s": round(time.time() - t0)})
            ny = v < bast
            if ny:
                bast = v
                torch.save({"k": a.k, "steg": tal, "r": a.r, "dl": dl_tillstand(ftm)}, UT / f"elev_k{a.k}.pt")
            print(f"steg {st['steg']}: träning {tr:.5f}, validering {v:.5f}{' (bästa)' if ny else ''}, "
                  f"{time.time() - t0:.0f} s", flush=True)
            (UT / f"logg_k{a.k}.json").write_text(json.dumps(logg), encoding="utf-8")
    print(f"klart: validering {v0:.5f} -> {bast:.5f}", flush=True)


if __name__ == "__main__":
    main()
