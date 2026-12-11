"""Destillering till 5 bilder per block: läraren är modellen som den kör idag (10 bilder per block, 8 steg tal / 3
lyssnande, vägledning i tre varianter). Eleven är samma modell och samma samplare, men med block om 5 bilder och en
liten LoRA (elev.DLinear) som tränas så att två halvblock blir som lärarens hela block.

Nollprovet (2026-12-10) visade att modellen utan träning tappar läppsynken med 5-block (synk r 0,51 -> 0,23,
läppslut 0,63 -> 0,25). Här får eleven samma brus, samma historik och villkor räknade precis som när den kör med
AF_BLOCK=5 (egna ljudfönster per halvblock), och lärs mot lärarens latenter genom hela samplaren (8 steg, CFG).
Elevens KV-minne (tre varianter) uppdateras med lärarens bilder, så att båda följer samma bana.

  twin/avatarforcing/.venv/Scripts/python.exe twin/avatarforcing/destill5.py [--steg 3000] [--r 32]
Ut: private/destill/block5.pt (bästa på valideringen) och logg_block5.json. af_motor laddar filen när AF_BLOCK=5.
"""
import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

# Väntar innan något laddas på kortet så länge private/destill/VANTA finns (kortet delas med andra jobb)
_V = Path(__file__).resolve().parent / "private" / "destill" / "VANTA"
while _V.exists() and "--prov" not in sys.argv:
    time.sleep(10)

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402
import elev  # noqa: E402
import graf  # noqa: E402
from destill import las, pcm24  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

UT = HERE / "private" / "destill"
TWIN = HERE.parent
B5, CTX = 5, 2
assert am.BLOCK == 10, "läraren ska köra med 10 bilder per block (AF_BLOCK ska inte vara satt)"


def kv_generell():
    """KV-skrivningen för valfri blocklängd (samma som originalet för 10)."""
    from models.avatarforcing import flow_transformer as ft

    def upd(kv, k_new, v_new):
        n = k_new.shape[2] - 2
        c = kv["k"].shape[2]
        if n + 2 >= c:
            kv["k"][:] = k_new[:, :, -c - 2:-2]; kv["v"][:] = v_new[:, :, -c - 2:-2]; return
        for x, new in ((kv["k"], k_new), (kv["v"], v_new)):
            x[:, :, :-n] = x[:, :, n:].clone(); x[:, :, -n:] = new[:, :, :-2]
    ft.Attention.update_kv_cache = staticmethod(upd)


class Halv:
    """Samplaren med 5-block (som graf.Brus._kropp, men utan graf, med gradient och eget KV-minne i tre varianter)."""

    def __init__(self, m):
        self.m, self.G, self.ftm = m, m.G, m.G.flow_transformer
        self.cache = None
        self.planer = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.pw = self.ftm.compute_wr_embedded(wr=torch.cat([m.r_s] * 3, 0), seq_len=B5 + CTX, train=False)
            t0 = self.ftm.t_embedder(torch.zeros(3 * (B5 + CTX), device="cuda")).unflatten(0, (3, B5 + CTX))
            self.pa0 = (self.ftm.adaLN_modulation(t0).chunk(6, dim=-1), t0,
                        self.ftm.final_layer.adaLN_modulation(t0).chunk(2, dim=-1))
        self.freq_src = next(mm.freqs_cis for mm in self.ftm.modules()
                             if hasattr(mm, "freqs_cis") and torch.is_tensor(mm.freqs_cis))
        self.a, self.u = m.a_cfg, m.u_cfg

    def lage(self):
        """Modellen som byggd för 5-block: lagrens blocklängd och 5-blockets mask (KV-minnet är 43 rader i stället
        för 38). Lärarens grafer pekar på den gamla masken och påverkas inte."""
        import contextlib
        from models.avatarforcing import flow_transformer as ft
        ftm = self.ftm
        if not hasattr(self, "_mask5"):
            T = ftm.block_bidir_causal_lookahead_mask.shape[0]
            self._mask5 = ft.make_block_bidir_causal_lookahead_mask(T, B5, 2).to(ftm.block_bidir_causal_lookahead_mask.device)

        @contextlib.contextmanager
        def cm():
            gammal = ftm.block_bidir_causal_lookahead_mask
            lager = [b.attn for b in ftm.blocks] + [b.cross_attn for b in ftm.blocks]
            ftm.block_bidir_causal_lookahead_mask = self._mask5
            for l in lager:
                l.num_frames_per_block = B5
            try:
                yield
            finally:
                ftm.block_bidir_causal_lookahead_mask = gammal
                for l in lager:
                    l.num_frames_per_block = 10
        return cm()

    def init(self, orig_init, lat50):
        """Elevens eget KV-minne (43 rader), fyllt som när modellen kör med AF_BLOCK=5."""
        G = self.G
        larare = G.kv_cache
        if self.cache is None:
            n = larare[0][0]["k"].shape[2] + 10 - B5
            self.cache = [({k: torch.zeros(t.shape[0], t.shape[1], n, t.shape[3], dtype=t.dtype, device=t.device)
                            for k, t in s.items()}, {k: t.clone() for k, t in c.items()}) for s, c in larare]
        G.kv_cache = self.cache
        elev.DLinear.PA[0] = True
        try:
            with self.lage():
                orig_init(lat50)
        finally:
            elev.DLinear.PA[0] = False
            G.kv_cache = larare
        # utanför inference_mode: annars går minnet inte att använda i träningens framåtpass
        self.cache = [({k: t.clone() for k, t in s.items()}, {k: t.clone() for k, t in c.items()}) for s, c in self.cache]

    def plan(self):
        ts = tuple(round(float(t), 3) for t in self.G.denoising_step_list)
        p = self.planer.get(ts)
        if p is None:
            tbl = self.G.scheduler.timesteps.detach().double().cpu()
            sig = self.G.scheduler.sigmas.detach().double().cpu()

            def sigma(t):
                return 0.0 if t == 0 else float(sig[(tbl - t).abs().argmin()])
            steg = []
            for i, t in enumerate(ts):
                nt = ts[i + 1] if i < len(ts) - 1 else t
                if sigma(t) > 0:
                    steg.append((i, sigma(t), sigma(nt)))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                pa = self.ftm.precompute_timestep_adaLN(timestep_list=list(ts), batch_size=3, seq_len=B5,
                                                        context_len=CTX, device="cuda")
            p = self.planer[ts] = (steg, pa)
        return p

    def villkor(self, a, u, mo):
        z = torch.zeros_like
        return self.ftm.compute_condition(wa=torch.cat([z(a), a, z(a)], 0), wa_user=torch.cat([z(u), z(u), u], 0),
                                          motion_user=torch.cat([z(mo), z(mo), mo], 0), train=False)

    def _rope(self, start_pos):
        graf._FAST.update(aktiv=True, buf=self.freq_src[start_pos:start_pos + B5 + CTX])

    def kor(self, x_prev, pc, start_pos, noise):
        steg, pa = self.plan()
        self._rope(start_pos)
        elev.DLinear.PA[0] = True
        with self.lage():
            return self._kor(x_prev, pc, noise, steg, pa)

    def _kor(self, x_prev, pc, noise, steg, pa):
        try:
            x_t = torch.cat([x_prev, noise], 1)
            for i, st, stp in steg:
                v = self.ftm.forward_with_precomputed(x=x_t.repeat(3, 1, 1), precomputed_c=pc, precomputed_adaLN=pa[i],
                                                      precomputed_wr=self.pw, start_pos=0, kv_cache_list=self.cache,
                                                      update_kv_cache=False)
                vu, va, vus = v.float().chunk(3, 0)
                vt = (vu + self.a * (va - vu) + self.u * (vus - vu))[:, CTX:]
                ny = x_t[:, CTX:].float()
                x0 = ny - st * vt
                r = stp / st
                ny = r * ny + ((1.0 - stp) - r * (1.0 - st)) * x0
                x_t = torch.cat([x_t[:, :CTX], ny.to(x_t.dtype)], 1)
            return x_t
        finally:
            elev.DLinear.PA[0] = False
            graf._FAST["aktiv"] = False

    def fm(self, x_prev, pc, start_pos, mal):
        """Flow matching: brusa lärarens halvblock till en av samplarens nivåer och lär hastigheten (brus - x0) i alla
        tre varianterna (som villkorsbortfall). Eleven lär sig då dra ett prov, inte gissa medelvärdet."""
        steg, pa = self.plan()
        i, st, _ = steg[int(torch.randint(len(steg), (1,)))]
        n = torch.randn_like(mal.float())
        x_t = torch.cat([x_prev, ((1 - st) * mal.float() + st * n).to(x_prev.dtype)], 1)
        self._rope(start_pos)
        elev.DLinear.PA[0] = True
        try:
            with self.lage():
                v = self.ftm.forward_with_precomputed(x=x_t.repeat(3, 1, 1), precomputed_c=pc, precomputed_adaLN=pa[i],
                                                      precomputed_wr=self.pw, start_pos=0, kv_cache_list=self.cache,
                                                      update_kv_cache=False)
        finally:
            elev.DLinear.PA[0] = False
            graf._FAST["aktiv"] = False
        return torch.nn.functional.mse_loss(v.float()[:, CTX:], (n - mal.float()).expand(3, -1, -1))

    @torch.no_grad()
    def uppdatera(self, x, pc, start_pos):
        self._rope(start_pos)
        elev.DLinear.PA[0] = True
        try:
            with self.lage():
                self.ftm.forward_with_precomputed(x=x.repeat(3, 1, 1), precomputed_c=pc, precomputed_adaLN=self.pa0,
                                                  precomputed_wr=self.pw, start_pos=0, kv_cache_list=self.cache,
                                                  update_kv_cache=True)
        finally:
            elev.DLinear.PA[0] = False
            graf._FAST["aktiv"] = False


def main():  # noqa: C901
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steg", type=int, default=3000)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ack", type=int, default=4, help="block per optimeringssteg")
    ap.add_argument("--lyssna", type=float, default=0.3, help="andel lyssnarklipp")
    ap.add_argument("--prov", type=int, default=0, help="kör bara så här många block (snabbprov av koden)")
    ap.add_argument("--fm", action="store_true", help="flow matching på lärarens halvblock i stället för regression "
                    "genom samplaren (regressionen gav ett medelvärde: dämpad mun och nick)")
    ap.add_argument("--fran", default="", help="börja från en sparad LoRA (t.ex. private/destill/block5.pt)")
    a = ap.parse_args()
    UT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = random.Random(0)
    kv_generell()

    robin = sorted(glob.glob(str(TWIN / "voice" / "samtal" / "*" / "*.wav")))
    syntes = sorted(glob.glob(str(TWIN / "private" / "turslut_sv" / "ljud" / "*_hel.wav")))
    val = sorted(glob.glob(str(TWIN / "private" / "eval" / "ljud" / "*.wav")))
    print(f"ljud: {len(robin)} Robin, {len(syntes)} syntes, {len(val)} validering", flush=True)

    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    G, ftm = m.G, m.G.flow_transformer
    m.decode = lambda *args, **kw: [None] * am.BLOCK  # bilderna behövs inte
    params = elev.lagg_till(ftm, a.r, float(a.r))
    for p in params:
        p.requires_grad_(True)
    print(f"elev: 5-block, LoRA r={a.r}, {sum(p.numel() for p in params) / 1e6:.1f} M parametrar", flush=True)
    if a.fran:
        elev.ladda(ftm, torch.load(a.fran, map_location="cpu", weights_only=False)["dl"])
        print(f"börjar från {a.fran}", flush=True)
    h = Halv(m)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * (0.5 + 0.5 * math.cos(math.pi * min(1.0, s / a.steg))))

    st = {"traning": True, "forl": [], "n": 0, "steg": 0, "halv": None, "block": 0}
    orig_init = m.init_cache

    def init_hook(lat50):
        orig_init(lat50)
        h.init(orig_init, lat50)
    m.init_cache = init_hook

    n12, n7 = am.CTX_F + am.BLOCK + 2 + am.LA_F, am.CTX_F + B5 + 2 + am.LA_F
    HOP, CF = am.HOP, am.CTX_F

    def drag(win, f12, norm):
        """Lärarens 12 rader och elevens två halvor (egna fönster, som när den kör med AF_BLOCK=5)."""
        if win is None:
            return f12, (f12[:, 0:7], f12[:, 5:12])
        assert len(win) == n12 * HOP, (len(win), n12 * HOP)
        f = m._wa(win, n12, norm)[:, CF:CF + 12]
        h1 = m._wa(win[:n7 * HOP], n7, norm)[:, CF:CF + 7]
        h2 = m._wa(win[5 * HOP:5 * HOP + n7 * HOP], n7, norm)[:, CF:CF + 7]
        return f, (h1, h2)

    def villkor_hook(avatar_win, user_win, user_motion, norm=None):
        if avatar_win is None and getattr(m, "vila12", None) is not None:
            N = m.vila12.shape[1]
            a12 = m.vila12[:, [(m._vila_i + j) % N for j in range(am.BLOCK + 2)]]
            m._vila_i = (m._vila_i + am.BLOCK) % N
            a12, ah = drag(None, a12, norm)
        else:
            a12, ah = drag(avatar_win, m.tyst12, norm)
        u12, uh = drag(user_win, m.tyst12, norm)
        mo = m.still_motion if user_motion is None else user_motion
        st["halv"] = [(ah[0], uh[0], mo[:, 0:7]), (ah[1], uh[1], mo[:, 5:12])]
        return ("graf", m._brus_for().villkor(a12, u12, mo))
    m.villkor = villkor_hook

    def denoise_hook(x_prev2, cond, start_pos):
        noise = torch.randn(1, am.BLOCK, x_prev2.shape[-1], device="cuda")
        x_l = m._brus_for(x_prev2.shape[-1]).kor(x_prev2, cond[1], start_pos, brus=noise)
        st["block"] += 1
        delar = [(x_prev2, noise[:, :5], x_l[:, 2:7], x_l[:, 0:7], start_pos),
                 (x_l[:, 5:7], noise[:, 5:], x_l[:, 7:12], x_l[:, 5:12], start_pos + 5)]
        for (aa, uu, mm), (xp, nz, mal, upd, sp) in zip(st["halv"], delar):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                elev.DLinear.PA[0] = True
                pc = h.villkor(aa, uu, mm)
                elev.DLinear.PA[0] = False
            if st["traning"]:
                with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    if a.fm:
                        loss = h.fm(xp.detach(), pc.detach(), sp, mal.detach())
                    else:
                        x_e = h.kor(xp.detach(), pc.detach(), sp, nz)
                        loss = torch.nn.functional.mse_loss(x_e[:, 2:].float(), mal.float())
                    (loss / (2 * a.ack)).backward()
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    x_e = h.kor(xp, pc, sp, nz)
                loss = torch.nn.functional.mse_loss(x_e[:, 2:].float(), mal.float())
            st["forl"].append(float(loss))
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                h.uppdatera(upd.to(x_prev2.dtype), pc, sp)
        if st["traning"]:
            st["n"] += 1
            if st["n"] % a.ack == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                st["steg"] += 1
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

    if a.prov:
        t = time.time()
        while st["block"] < a.prov:
            kor_klipp(ihop(robin, 4.0), False)
        print(f"snabbprov: {st['block']} block, förlust {np.mean(st['forl']):.5f}, {st['steg']} optimeringssteg, "
              f"{time.time() - t:.1f} s, minne {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        return

    val_pcm = [pcm24(*las(f)) for f in val]

    def validera():
        torch.manual_seed(123)
        st["traning"] = False
        st["forl"] = []
        for p in val_pcm:
            kor_klipp(p, False)
        v = float(np.mean(st["forl"]))
        st["traning"] = True
        st["forl"] = []
        torch.manual_seed(1000 + st["steg"])
        return v

    v0 = validera()
    print(f"validering före träning (5-block utan träning): {v0:.5f}", flush=True)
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
            namn = "block5_fm.pt" if a.fm else "block5.pt"
            if ny or a.fm:
                bast = min(bast, v)
                torch.save({"block": B5, "r": a.r, "dl": elev.tillstand(ftm)}, UT / namn)
            print(f"steg {st['steg']}: träning {tr:.5f}, validering {v:.5f}{' (bästa)' if ny else ''}, "
                  f"{time.time() - t0:.0f} s", flush=True)
            (UT / ("logg_block5_fm.json" if a.fm else "logg_block5.json")).write_text(json.dumps(logg), encoding="utf-8")
    print(f"klart: validering {v0:.5f} -> {bast:.5f}", flush=True)


if __name__ == "__main__":
    main()
