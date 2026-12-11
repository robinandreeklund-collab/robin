"""CUDA-grafer för Avatar Forcings brusborttagning: hela blocket (alla steg + KV-uppdateringen) spelas in en gång och
skickas sedan som ett enda paket till grafikkortet.

Varför: transformern är liten (12 rader), så tiden går åt till tusentals små kärnanrop och väntan på processorn. När
språkmodellen samtidigt skriver (LM Studio på samma kort) får varje anrop vänta på sin tur, och ett block tog 380 ms i
stället för 80 (mätt med profilera.py). Då hann ansiktet inte med realtid i början av varje svar, och bilden hackade.

Det som gör det möjligt:
- RoPE-positionen läses från en fast buffert (fylls före varje uppspelning) i stället för att skivas ur tabellen med
  start_pos: en graf per läge (tal/lyssna) räcker, inte en per position.
- KV-cachen skrivs på plats (korsuppmärksamheten bytte förut ut sina tensorer, och initieringen skapade nya), så att
  grafen alltid pekar på samma minne.
- Villkorens tidsdel (adaLN) och referensdelen är desamma i varje block: räknas en gång. Bara ljudvillkoret kopieras in.
- Uppdateringen x_t -> x_t+1 med färdiga skalärer (samma formel som solve_closed, utan dess .item()/maskindexering
  som tvingade processorn att vänta på kortet), och det sista steget (brusnivå 0, gör ingenting) hoppas över.
"""
import torch

_FANGST = None


def _fangst():
    """Egen ström att spela in graferna på. Utan den spelar röst, taltolk och ansikte in på PyTorchs gemensamma
    standardström och får samma arbetsminne i cuBLAS. Körs två grafer samtidigt på var sin ström kan deras
    multiplikationer dela flaggor i det minnet och vänta på varandra för evigt: processen låste sig så med kortet
    på 97 % (2026-12-10 och 2026-12-11, se twin/gpu/vakt.py)."""
    global _FANGST
    if _FANGST is None:
        _FANGST = torch.cuda.Stream()
    return _FANGST


import lora

FT = None  # flow_transformer-modulen (sätts av installera)
_FAST = {"aktiv": False, "buf": None}


def installera(G):
    """Lappar in fast RoPE-buffert och KV-skrivning på plats i modellens kod."""
    global FT
    import models.avatarforcing.flow_transformer as ft
    FT = ft
    if getattr(ft, "_graf_lappad", False):
        return
    orig_q, orig_k = ft.apply_rotary_emb_q, ft.apply_rotary_emb_k

    def rq(xq, freqs_cis, start_pos=0):
        b = _FAST["buf"]
        if _FAST["aktiv"] and b is not None and xq.shape[2] == b.shape[0]:
            return orig_q(xq, b, start_pos=0)
        return orig_q(xq, freqs_cis, start_pos=start_pos)

    def rk(xk, freqs_cis, start_pos=0):
        b = _FAST["buf"]
        if _FAST["aktiv"] and b is not None and xk.shape[2] == b.shape[0]:
            return orig_k(xk, b, start_pos=0)
        return orig_k(xk, freqs_cis, start_pos=start_pos)
    ft.apply_rotary_emb_q, ft.apply_rotary_emb_k = rq, rk

    def append_pa_plats(kv_cache, k_new, v_new):  # samma som originalet, men på plats
        kv_cache["k"].copy_(k_new[:, :, -4:-2, :])
        kv_cache["v"].copy_(v_new[:, :, -4:-2, :])
    ft.CrossAttention.append_kv_to_buffer = staticmethod(append_pa_plats)

    orig_init = G.initialize_kv_cache

    def init_pa_plats(batch_size, dtype, device):
        if getattr(G, "kv_cache", None) is not None:
            for s, c in G.kv_cache:
                for d in (s, c):
                    d["k"].zero_()
                    d["v"].zero_()
            return
        orig_init(batch_size, dtype, device)
    G.initialize_kv_cache = init_pa_plats
    ft._graf_lappad = True


def lappa_avkodare():
    """Avkodarens ToFlow byggde sitt koordinatnät i numpy och kopierade det till kortet i varje lager och varje anrop
    (processorn väntade på kortet varje gång, och det går inte att spela in som graf). Nu skapas nätet en gång per
    storlek, direkt på kortet."""
    import torch.nn.functional as F
    import models.avatarforcing.styledecoder as sd
    if getattr(sd, "_graf_lappad", False):
        return
    nat = {}

    def fram(self, input, style, feat, skip=None):
        out = self.conv(input, style)
        out = out + self.bias
        h = input.size(2)
        key = (h, input.device)
        if key not in nat:
            xs = torch.linspace(-1, 1, h, dtype=torch.float64, device=input.device)
            gx, gy = torch.meshgrid(xs, xs, indexing="xy")  # som np.meshgrid
            nat[key] = torch.stack([gx, gy], 2).float().unsqueeze(0)
        if skip is not None:
            skip = self.upsample(skip)
            out = out + skip
        sampler = torch.tanh(out[:, 0:2, :, :])
        mask = torch.sigmoid(out[:, 2:3, :, :])
        flow = sampler.permute(0, 2, 3, 1) + nat[key]
        feat_warp = F.grid_sample(feat, flow, align_corners=False) * mask
        return feat_warp, feat_warp + input * (1.0 - mask), out, flow
    sd.ToFlow.forward = fram
    sd._graf_lappad = True


def lappa_modconv():
    """Avkodarens ModulatedConv2d (StyleGAN2) räknade nya faltningsvikter för varje bild (vikt * stil, demodulerad)
    och körde en grupperad faltning med dem. Samma sak matematiskt: skala indata med stilen, falta med de fasta
    vikterna och lägg demoduleringen på utdata (d[b,o] = 1/sqrt(sum_i W²[o,i]·s[b,i]² + 1e-8)). Fasta vikter går att
    bygga till TensorRT (trt_avkodare.py: Myelin klarade inte faltning med beräknade vikter) och slipper skapa
    vikterna per bild."""
    import torch.nn.functional as F
    import models.avatarforcing.styledecoder as sd
    if getattr(sd, "_modconv_lappad", False):
        return

    def fram(self, input, style):
        batch = input.shape[0]
        s = self.modulation(style)  # (B, Cin)
        w = self.scale * self.weight[0]  # (Cout, Cin, k, k)
        x = input * s[:, :, None, None]
        if self.upsample:
            out = F.conv_transpose2d(x, w.transpose(0, 1), padding=0, stride=2)
        elif self.downsample:
            out = F.conv2d(self.blur(x), w, padding=0, stride=2)
        else:
            out = F.conv2d(x, w, padding=self.padding)
        if self.demodulate:
            d = torch.rsqrt((s * s) @ w.pow(2).sum([2, 3]).t() + 1e-8)  # (B, Cout)
            out = out * d[:, :, None, None]
        if self.upsample:
            out = self.blur(out)
        return out
    sd.ModulatedConv2d.forward = fram
    sd._modconv_lappad = True


class Brus:
    """Brusborttagning för ett läge (stegen och LoRA-skalan är inbakade i grafen)."""

    def __init__(self, G, steg: torch.Tensor, r_s: torch.Tensor, a_cfg: float, u_cfg: float, block: int, ctx: int,
                 dim: int, pool=None):
        self.G, self.a, self.u, self.block, self.ctx = G, a_cfg, u_cfg, block, ctx
        ftm = G.flow_transformer
        ts = [float(t) for t in steg]
        tbl = G.scheduler.timesteps.detach().double().cpu()
        sig = G.scheduler.sigmas.detach().double().cpu()

        def sigma(t):
            return 0.0 if t == 0 else float(sig[(tbl - t).abs().argmin()])
        # (index i adaLN-tabellen, sigma_t, sigma_t+1) för stegen som gör något
        self.plan = []
        for i, t in enumerate(ts):
            nt = ts[i + 1] if i < len(ts) - 1 else t
            st, stp = sigma(t), sigma(nt)
            if st > 0:
                self.plan.append((i, st, stp))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.pw = ftm.compute_wr_embedded(wr=torch.cat([r_s] * 3, 0), seq_len=block + ctx, train=False)
            self.pa = ftm.precompute_timestep_adaLN(timestep_list=ts, batch_size=3, seq_len=block, context_len=ctx,
                                                    device=r_s.device)
            # KV-uppdateringen körs alltid med t=0 (som G.update_kv_cache, men utan dess tabell från processorn)
            t0 = ftm.t_embedder(torch.zeros(3 * (block + ctx), device=r_s.device)).unflatten(0, (3, block + ctx))
            self.pa0 = (ftm.adaLN_modulation(t0).chunk(6, dim=-1), t0, ftm.final_layer.adaLN_modulation(t0).chunk(2, dim=-1))
        self.x_in = torch.zeros(1, ctx, dim, device="cuda")
        self.noise = torch.zeros(1, block, dim, device="cuda")
        self.pc = None   # statisk kopia av ljudvillkoret (skapas vid första anropet, rätt form/typ)
        self.out = None
        self.graph = None
        self.pool = pool
        self.skala = lora.SKALA[0]
        self.freq_src = next(m.freqs_cis for m in ftm.modules() if hasattr(m, "freqs_cis") and torch.is_tensor(m.freqs_cis))
        self.freq_buf = torch.zeros_like(self.freq_src[:block + ctx])

    def villkor(self, a, u, mo):
        """Bara ljud-/användarvillkoret (pc); tid och referens är förberäknade."""
        ftm = self.G.flow_transformer
        z = torch.zeros_like
        return ftm.compute_condition(wa=torch.cat([z(a), a, z(a)], 0), wa_user=torch.cat([z(u), z(u), u], 0),
                                     motion_user=torch.cat([z(mo), z(mo), mo], 0), train=False)

    def _kropp(self):
        G, ftm = self.G, self.G.flow_transformer
        x_t = torch.cat([self.x_in, self.noise], 1)
        for i, st, stp in self.plan:
            v = ftm.forward_with_precomputed(x=x_t.repeat(3, 1, 1), precomputed_c=self.pc, precomputed_adaLN=self.pa[i],
                                             precomputed_wr=self.pw, start_pos=0, kv_cache_list=G.kv_cache,
                                             update_kv_cache=False)
            vu, va, vus = v.float().chunk(3, 0)
            vt = (vu + self.a * (va - vu) + self.u * (vus - vu))[:, self.ctx:]
            ny = x_t[:, self.ctx:]
            x0 = ny - st * vt
            r = stp / st
            ny = r * ny + ((1.0 - stp) - r * (1.0 - st)) * x0
            x_t = torch.cat([x_t[:, :self.ctx], ny], 1)
        ftm.forward_with_precomputed(x=x_t.repeat(3, 1, 1), precomputed_c=self.pc, precomputed_adaLN=self.pa0,
                                     precomputed_wr=self.pw, start_pos=0, kv_cache_list=G.kv_cache, update_kv_cache=True)
        return x_t

    def kor(self, x_prev, pc, start_pos: int, eager: bool = False, brus=None) -> torch.Tensor:
        """x_prev (1, ctx, D), pc (villkor()), start_pos (RoPE) -> (1, ctx+block, D)."""
        self.x_in.copy_(x_prev)
        if brus is None:
            self.noise.normal_()
        else:
            self.noise.copy_(brus)
        self.freq_buf.copy_(self.freq_src[start_pos:start_pos + self.block + self.ctx])
        if self.pc is None:
            self.pc = pc.clone()
        else:
            self.pc.copy_(pc)
        if eager:
            _FAST.update(aktiv=True, buf=self.freq_buf)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    return self._kropp().clone()
            finally:
                _FAST["aktiv"] = False
        if self.graph is None:
            self._spela_in()
        self.graph.replay()
        return self.out.clone()

    def _spela_in(self):
        G = self.G
        spar = [(d["k"].clone(), d["v"].clone()) for s, c in G.kv_cache for d in (s, c)]
        nz = self.noise.clone()
        _FAST.update(aktiv=True, buf=self.freq_buf)
        try:
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for _ in range(2):  # uppvärmning (cuBLAS-planer m.m.) innan inspelningen
                    self._kropp()
            torch.cuda.current_stream().wait_stream(st)
            # uppvärmningen skrev i KV-cachen: tillbaka till läget före
            for (k, v), d in zip(spar, [d for s, c in G.kv_cache for d in (s, c)]):
                d["k"].copy_(k)
                d["v"].copy_(v)
            self.noise.copy_(nz)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=self.pool, stream=_fangst()), \
                    torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                self.out = self._kropp()
        finally:
            _FAST["aktiv"] = False


class BrusElev:
    """Brusborttagning med eleven (destill.py, elev.py): K steg, en variant (allt villkor på en gång), batch 1.
    Cachen är en vy av lärarens ljudvariant (index 1) i G.kv_cache: init_cache och sessionsbyten (byt_till) fungerar
    som förut, och eleven läser och skriver bara sin del."""

    def __init__(self, G, steg: list, r_s: torch.Tensor, block: int, ctx: int, dim: int, pool=None):
        import elev
        self.elev = elev
        self.G, self.block, self.ctx = G, block, ctx
        ftm = G.flow_transformer
        tbl = G.scheduler.timesteps.detach().double().cpu()
        sig = G.scheduler.sigmas.detach().double().cpu()

        def sigma(t):
            return 0.0 if t == 0 else float(sig[(tbl - t).abs().argmin()])
        ts = [float(t) for t in steg] + [0.0]
        self.plan = [(i, sigma(ts[i]), sigma(ts[i + 1])) for i in range(len(steg))]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.pw = ftm.compute_wr_embedded(wr=r_s, seq_len=block + ctx, train=False)
            self.pa = ftm.precompute_timestep_adaLN(timestep_list=[float(t) for t in steg], batch_size=1, seq_len=block,
                                                    context_len=ctx, device=r_s.device)
            t0 = ftm.t_embedder(torch.zeros(block + ctx, device=r_s.device)).unflatten(0, (1, block + ctx))
            self.pa0 = (ftm.adaLN_modulation(t0).chunk(6, dim=-1), t0, ftm.final_layer.adaLN_modulation(t0).chunk(2, dim=-1))
        self.x_in = torch.zeros(1, ctx, dim, device="cuda")
        self.noise = torch.zeros(1, block, dim, device="cuda")
        self.pc = None
        self.out = None
        self.graph = None
        self.pool = pool
        self.freq_src = next(m.freqs_cis for m in ftm.modules() if hasattr(m, "freqs_cis") and torch.is_tensor(m.freqs_cis))
        self.freq_buf = torch.zeros_like(self.freq_src[:block + ctx])

    def _cache(self):
        return [({"k": s["k"][1:2], "v": s["v"][1:2]}, {"k": c["k"][1:2], "v": c["v"][1:2]}) for s, c in self.G.kv_cache]

    def villkor(self, a, u, mo):
        return self.G.flow_transformer.compute_condition(wa=a, wa_user=u, motion_user=mo, train=False)

    def _kropp(self):
        ftm, cache = self.G.flow_transformer, self._cache()
        x_t = torch.cat([self.x_in, self.noise], 1)
        for i, st, stp in self.plan:
            v = ftm.forward_with_precomputed(x=x_t, precomputed_c=self.pc, precomputed_adaLN=self.pa[i],
                                             precomputed_wr=self.pw, start_pos=0, kv_cache_list=cache, update_kv_cache=False)
            vt = v.float()[:, self.ctx:]
            ny = x_t[:, self.ctx:].float()
            x0 = ny - st * vt
            r = stp / st
            ny = r * ny + ((1.0 - stp) - r * (1.0 - st)) * x0
            x_t = torch.cat([x_t[:, :self.ctx], ny.to(x_t.dtype)], 1)
        ftm.forward_with_precomputed(x=x_t, precomputed_c=self.pc, precomputed_adaLN=self.pa0, precomputed_wr=self.pw,
                                     start_pos=0, kv_cache_list=cache, update_kv_cache=True)
        return x_t

    def kor(self, x_prev, pc, start_pos: int, eager: bool = False, brus=None) -> torch.Tensor:
        self.x_in.copy_(x_prev)
        if brus is None:
            self.noise.normal_()
        else:
            self.noise.copy_(brus)
        self.freq_buf.copy_(self.freq_src[start_pos:start_pos + self.block + self.ctx])
        if self.pc is None:
            self.pc = pc.clone()
        else:
            self.pc.copy_(pc)
        _FAST.update(aktiv=True, buf=self.freq_buf)
        self.elev.DLinear.PA[0] = True
        try:
            if eager:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    return self._kropp().clone()
            if self.graph is None:
                self._spela_in()
        finally:
            self.elev.DLinear.PA[0] = False
            _FAST["aktiv"] = False
        self.graph.replay()
        return self.out.clone()

    def _spela_in(self):  # (anropas med PA och _FAST påslagna)
        cache = [d for s, c in self.G.kv_cache for d in (s, c)]
        spar = [(d["k"].clone(), d["v"].clone()) for d in cache]
        nz = self.noise.clone()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(2):
                self._kropp()
        torch.cuda.current_stream().wait_stream(st)
        for (k, v), d in zip(spar, cache):
            d["k"].copy_(k)
            d["v"].copy_(v)
        self.noise.copy_(nz)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=self.pool, stream=_fangst()), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.out = self._kropp()


class Inspelad:
    """En ren GPU-funktion (inga sidoeffekter, fasta former) som CUDA-graf: första anropet spelar in, sedan kopieras
    bara indata in och grafen spelas upp. Utdata är grafens egen tensor (skrivs över vid nästa anrop)."""

    def __init__(self, fn, pool=None):
        self.fn, self.pool, self.g, self.ins, self.out = fn, pool, None, None, None

    def __call__(self, *args):
        if self.g is None:
            self.ins = [a.clone() for a in args]
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for _ in range(2):
                    self.fn(*self.ins)
            torch.cuda.current_stream().wait_stream(st)
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g, pool=self.pool, stream=_fangst()), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                self.out = self.fn(*self.ins)
        else:
            for d, s in zip(self.ins, args):
                d.copy_(s)
        self.g.replay()
        return self.out
