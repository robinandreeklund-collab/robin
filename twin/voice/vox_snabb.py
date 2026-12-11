"""Snabb väg för VoxCPM2: samma vikter och samma räkning som voxcpm.model.voxcpm2, men som färdiga CUDA-grafer.

Används av voice_server_vox.py om inte VOX_SNABB=0. Skillnaderna mot originalet:

  prompten   Ordningen är [röstklipp][promptens text + ny text][promptens ljud]. Allt före den nya texten ligger kvar i
             KV-cachen mellan fraserna, och ljudets inbäddningar är uträknade en gång. Resten (ny text + promptens ljud)
             räknas i en graf med fast längd (HINKAR); det som är utfyllnad maskas bort och skrivs över av talet.
  ljudbiten  En graf för brusstegen, avkodaren och omsamplingen till 24 kHz, och en för nästa steg i språkmodellerna.
             Den andra läggs i kö innan ljudet hämtas, så kortet räknar vidare medan ljudet skickas.
  avkodaren  Utan viktnormer (samma vikter, uträknade en gång) och med sina lägen i fasta buffertar.
  omsampling Samma filter som scipy.signal.resample_poly(w, 1, 2), men med minne över bitgränserna. Förut filtrerades
             varje bit för sig, vilket gav ett litet fel i skarven var 160:e ms. Ljudet kommer 0,4 ms senare.

På processorn körs samma funktioner utan grafer (test_vox_snabb.py jämför dem med originalet).
"""
import copy
import os
import time

import numpy as np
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

import torch.nn.functional as F
from scipy.signal import firwin
from torch import nn

HINKAR = (64, 128, 192, 256)  # promptgrafernas längder; längre prompter tas i flera omgångar
KV = int(os.environ.get("VOX_SNABB_KV", "1024"))  # prompten är ~350 positioner, resten räcker till ~100 s tal per fras
KOMPILERA = os.environ.get("VOX_SNABB_KOMPILERA", "1") == "1"  # torch.compile innan graferna spelas in

# Hjärnan ligger i en annan process med lägst grafikprioritet och får bara kortet när rösten inte har något i kö. Graferna
# fyllde kortet helt: 54 tokens på 109 s medan rösten talade oavbrutet (460 i sekunden ensam, 2026-12-10). Efter de
# första LUFT_EFTER bitarna (ansiktet börjar på 0,44 s ljud) töms därför kön och rösten väntar LUFT_MS per ljudbit.
LUFT_MS = float(os.environ.get("VOX_LUFT_MS", "1"))
LUFT_EFTER = 3
KOMPILERA_PROMPT = os.environ.get("VOX_PROMPT_KOMPILERA", "1") == "1"
INT8 = os.environ.get("VOX_INT8", "1") == "1"  # språkmodellernas vikter i 8 bitar (röst-LoRA:n måste vara inbakad först)
LATT = os.environ.get("VOX_LATT", "1") == "1"  # det som sällan används ligger i vanligt minne


# ---------------------------------------------------------------- grafikminnet

class _OrdCpu(nn.Module):
    """Ordtabellen (287 MB) i vanligt minne: en fras slår upp några tiotal rader."""

    def __init__(self, emb):
        super().__init__()
        self.dev = emb.weight.device
        self.emb = emb.to("cpu")

    def forward(self, ids):
        return self.emb(ids.to("cpu", torch.long)).to(self.dev)


def _flytta(mod, dev):
    mod.to(dev)
    for m in mod.modules():  # viktnormernas uträknade vikter är inte parametrar och följer inte med
        if hasattr(m, "weight_g"):
            m.weight = m.weight.detach().to(dev)


def latta(tm):
    """Flyttar det som den snabba vägen inte räknar med från kortet: ordtabellen, ljudkodaren, originalets avkodare och
    KV-cacher, och kortar tabellerna för positionerna (32768 rader, vi använder högst KV)."""
    tm.base_lm.embed_tokens = _OrdCpu(tm.base_lm.embed_tokens)
    for lm in (tm.base_lm, tm.feat_encoder.encoder, tm.feat_decoder.estimator.decoder):
        r = lm.rope_emb
        if r is not None:
            r.cos_cached, r.sin_cached = r.cos_cached[:2048].clone(), r.sin_cached[:2048].clone()
    tm.base_lm.kv_cache = tm.residual_lm.kv_cache = None
    _flytta(tm.audio_vae, "cpu")
    tm._latt = True


class _Int8(nn.Module):
    """Linjärt lager med vikten i int8 och en skala per rad; räknas i modellens vanliga precision."""

    def __init__(self, lin):
        super().__init__()
        w = lin.weight.data.float()
        skala = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
        self.register_buffer("w8", (w / skala).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("skala", skala)
        self.bias = lin.bias
        lin.weight.data = torch.empty(0, device=w.device, dtype=lin.weight.dtype)  # även LoRA-listan håller i vikten

    def forward(self, x):
        return F.linear(x, (self.w8 * self.skala).to(x.dtype), self.bias)


def till_int8(mod):
    for namn, b in list(mod.named_children()):
        if isinstance(b, nn.Linear) or hasattr(b, "lora_A"):
            setattr(mod, namn, _Int8(b))
        else:
            till_int8(b)


class kodaren_pa_kortet:
    """with kodaren_pa_kortet(tm): ljudkodaren ligger på kortet medan ett röstklipp kodas."""

    def __init__(self, tm):
        self.tm = tm if getattr(tm, "_latt", False) else None

    def __enter__(self):
        if self.tm is not None:
            _flytta(self.tm.audio_vae.encoder, self.tm.device)

    def __exit__(self, *a):
        if self.tm is not None:
            _flytta(self.tm.audio_vae.encoder, "cpu")
            torch.cuda.empty_cache()


def aterstall(tm):
    """Innan paketets egen slinga används som reserv: avkodaren och kodaren tillbaka på kortet."""
    if getattr(tm, "_latt", False):
        _flytta(tm.audio_vae, tm.device)


# ---------------------------------------------------------------- avkodaren

class _Conv(nn.Module):
    """CausalConv1d med vänsterkanten i en fast buffert."""

    def __init__(self, m, kant):
        super().__init__()
        self.m, self.kant = m, kant
        if kant:
            self.register_buffer("lage", torch.zeros(1, m.in_channels, kant, dtype=m.weight.dtype, device=m.weight.device))

    def forward(self, x):
        if self.kant:
            x = torch.cat([self.lage, x], -1)
            self.lage.copy_(x[..., -self.kant:])
        m = self.m
        return F.conv1d(x, m.weight, m.bias, m.stride, 0, m.dilation, m.groups)


class _ConvUpp(nn.Module):
    """CausalTransposeConv1d med förra bitens sista ram i en fast buffert."""

    def __init__(self, m, trim):
        super().__init__()
        self.m, self.trim, self.ram = m, trim, (m.kernel_size[0] - 1) // m.stride[0]
        self.register_buffer("lage", torch.zeros(1, m.in_channels, self.ram, dtype=m.weight.dtype, device=m.weight.device))

    def forward(self, x):
        x = torch.cat([self.lage, x], -1)
        self.lage.copy_(x[..., -self.ram:])
        m = self.m
        y = F.conv_transpose1d(x, m.weight, m.bias, m.stride, 0, 0, m.groups, m.dilation)
        return y[..., self.ram * m.stride[0]: y.shape[-1] - self.trim]


class _Snake(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class Avkodare(nn.Module):
    """AudioVAE:s avkodare, en ljudbit i taget: [1, 64, 4] -> 24 kHz [3840]. Originalets moduler ändras inte."""

    def __init__(self, vae):
        super().__init__()
        for m in vae.decoder.modules():
            if hasattr(m, "weight_g"):  # uträknad vikt (räknas om vid varje anrop); kan inte kopieras med sin gradient
                m.weight = m.weight.detach()
        self.dec = copy.deepcopy(vae.decoder).requires_grad_(False)
        self._byt(self.dec)
        d = self.dec
        # villkoret på samplingsfrekvensen är detsamma hela tiden
        idx = None if d.sr_bin_boundaries is None else d.get_sr_idx(
            torch.tensor([vae.out_sample_rate], dtype=torch.int32, device=d.sr_bin_boundaries.device))
        self.register_buffer("idx", idx)
        p = next(d.parameters())
        # samma filter som resample_poly(w, 1, 2)
        self.register_buffer("fir", torch.tensor(firwin(41, 0.5, window=("kaiser", 5.0)), dtype=p.dtype,
                                                 device=p.device).flip(0).view(1, 1, -1))
        self.register_buffer("fir_lage", torch.zeros(1, 1, 40, dtype=p.dtype, device=p.device))

    def _byt(self, mod):
        for namn, b in list(mod.named_children()):
            typ = type(b).__name__
            if typ in ("CausalConv1d", "CausalTransposeConv1d"):
                if hasattr(b, "weight_g"):
                    nn.utils.remove_weight_norm(b)
                kant = getattr(b, f"_{typ}__padding") * 2 - getattr(b, f"_{typ}__output_padding")
                setattr(mod, namn, (_Conv if typ == "CausalConv1d" else _ConvUpp)(b, kant))
            elif typ == "Snake1d":
                setattr(mod, namn, _Snake(b.alpha))
            else:
                self._byt(b)

    def nollstall(self):
        for n, b in self.named_buffers():
            if n.endswith("lage"):
                b.zero_()

    def ljud48(self, z):
        d = self.dec
        if self.idx is None:
            return d.model(z)
        for lager, villkor in zip(d.model, d.sr_cond_model):
            if villkor is not None:
                z = villkor(z, self.idx)
            z = lager(z)
        return z

    def forward(self, z):
        x = torch.cat([self.fir_lage, self.ljud48(z)], -1)
        self.fir_lage.copy_(x[..., -40:])
        return F.conv1d(x, self.fir, stride=2).flatten()


# ---------------------------------------------------------------- språkmodellerna med en fast KV-cache

def _rot(x, cos, sin):
    a, b = x.float().chunk(2, -1)
    return (torch.cat((a, b), -1) * cos + torch.cat((-b, a), -1) * sin).to(x.dtype)


class _Lm:
    """MiniCPMModel (base_lm eller residual_lm). kv: [lager, 2, kv-huvuden, KV, dim]."""

    def __init__(self, lm, dtype, dev):
        self.lm = lm
        a = lm.layers[0].self_attn
        self.h, self.g, self.d = a.num_heads, a.num_key_value_heads, a.head_dim
        assert not lm.config.use_mup
        self.kv = torch.zeros(len(lm.layers), 2, self.g, KV, self.d, dtype=dtype, device=dev)

    def _qkv(self, at, x, cs):
        n = x.shape[0]
        q = at.q_proj(x).view(n, self.h, self.d).transpose(0, 1)
        k = at.k_proj(x).view(n, self.g, self.d).transpose(0, 1)
        v = at.v_proj(x).view(n, self.g, self.d).transpose(0, 1)
        if cs is not None:
            q, k = _rot(q, *cs), _rot(k, *cs)
        # huvudena som delar nyckel läggs efter varandra som fler frågor: [g, h/g * n, d]
        return q.reshape(self.g, -1, self.d), k, v

    def __call__(self, x, pos, tidigare):
        """x: [n, c] på positionerna pos. tidigare: [KV], sant där cachen gäller. Frågan ser cachen och sig själv bakåt."""
        n = x.shape[0]
        r = self.lm.rope_emb
        cs = None if r is None else (r.cos_cached[pos], r.sin_cached[pos])
        bakat = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
        mask = torch.cat([tidigare.expand(n, -1), bakat], 1).repeat(self.h // self.g, 1)[None]
        ks, vs = [], []
        for i, l in enumerate(self.lm.layers):
            at = l.self_attn
            q, k, v = self._qkv(at, l.input_layernorm(x), cs)
            y = F.scaled_dot_product_attention(q, torch.cat([self.kv[i, 0], k], 1), torch.cat([self.kv[i, 1], v], 1),
                                               attn_mask=mask)
            x = x + at.o_proj(y.reshape(self.h, n, self.d).transpose(0, 1).reshape(n, -1))
            x = x + l.mlp(l.post_attention_layernorm(x))
            ks.append(k)
            vs.append(v)
        # cachen läses av alla lager först och skrivs en gång, i stället för en kopia per lager
        self.kv.index_copy_(3, pos, torch.stack([torch.stack(ks), torch.stack(vs)], 1))
        return self.lm.norm(x)


# ---------------------------------------------------------------- graferna

class _Graf:
    """En funktion utan argument som läser och skriver fasta buffertar. På kortet spelas den in som en CUDA-graf."""

    def __init__(self, f, pool, kompilera):
        self.f, self.g = f, None
        if pool is None:
            return
        if kompilera:
            f = torch.compile(f, fullgraph=True, dynamic=False)
        # utan benchmark: cuDNN:s provkörningar tog uppstarten från 8,2 till 13,5 GB, mer än vad som är ledigt bredvid hjärnan
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False):
            for _ in range(3):
                f()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=_fangst()):
                f()
        self.g = g

    def __call__(self):
        self.g.replay() if self.g is not None else self.f()


class Snabb:
    def __init__(self, tm, kompilera=KOMPILERA):
        self.tm, self.kompilera = tm, kompilera
        p = tm.lm_to_dit_proj.weight
        self.dev, self.dtype = p.device, p.dtype
        self.cuda = self.dev.type == "cuda"
        self.pool = torch.cuda.graph_pool_handle() if self.cuda else None
        c, P, D = tm.config.lm_config.hidden_size, tm.patch_size, tm.feat_dim
        with torch.no_grad():
            self.bas, self.res = _Lm(tm.base_lm, self.dtype, self.dev), _Lm(tm.residual_lm, self.dtype, self.dev)
            self.avk = Avkodare(tm.audio_vae).eval()
            if INT8:
                till_int8(tm.base_lm.layers)
                till_int8(tm.residual_lm.layers)
            if LATT and self.cuda:
                latta(tm)

            def noll(*s, dtype=self.dtype):
                return torch.zeros(*s, dtype=dtype, device=self.dev)
            self.alla = torch.arange(KV, device=self.dev)
            self.pos = noll(1, dtype=torch.long)       # nästa lediga position i cachen
            self.h_bas, self.h_res = noll(1, c), noll(1, c)
            self.brus, self.forra = noll(1, D, P), noll(1, P, D)
            self.cfg = noll(1)
            self.ljud, self.slut = noll(3840, dtype=torch.float32), noll(1, dtype=torch.long)
            self.in_x, self.in_ljud = noll(HINKAR[-1], c), noll(HINKAR[-1], 1)
            self.in_n = noll(1, dtype=torch.long)      # antal riktiga positioner i hinken
        self.ljud_cpu = torch.zeros(3840, pin_memory=self.cuda)
        self.slut_cpu = torch.zeros(1, dtype=torch.long, pin_memory=self.cuda)
        self.roster, self.aktiv = {}, None
        self.g_ljud, self.g_prompt, self.g_nasta = {}, {}, None

    # ---- det som graferna räknar

    def _prompt(self, hink):
        def f():
            tm, x, ar_ljud = self.tm, self.in_x[:hink], self.in_ljud[:hink]
            pos, tidigare = self.pos + self.alla[:hink], self.alla < self.pos
            y = self.bas(x, pos, tidigare)
            y = torch.where(ar_ljud > 0, tm.fsq_layer(y), y)
            r = self.res(tm.fusion_concat_proj(torch.cat((y, ar_ljud * x), -1)), pos, tidigare)
            self.h_bas.copy_(y.index_select(0, self.in_n - 1))
            self.h_res.copy_(r.index_select(0, self.in_n - 1))
            self.pos.add_(self.in_n)
        return f

    def _tider(self, steg):
        """Brusstegens tider exakt som UnifiedCFM räknar dem (i modellens precision), och deras inbäddningar."""
        s = torch.linspace(1, 0, steg + 1, device=self.dev, dtype=self.dtype)
        s = s + 1.0 * (torch.cos(torch.pi / 2 * s) - 1 + s)
        t, dt, ut = s[0], s[0] - s[1], []
        for i in range(1, len(s)):
            ut.append((t, dt))
            t = t - dt
            if i < len(s) - 1:
                dt = t - s[i + 1]
        est = self._est()
        ts = torch.stack([a for a, _ in ut])
        emb = est.time_mlp(est.time_embeddings(ts).to(self.dtype)) + \
            est.delta_time_mlp(est.time_embeddings(torch.zeros_like(ts)).to(self.dtype))
        return emb, torch.stack([b for _, b in ut])

    def _est(self):
        e = self.tm.feat_decoder.estimator
        return getattr(e, "_orig_mod", e)

    def _ljud(self, steg):
        emb, dts = self._tider(steg)
        noll_steg = max(1, int((steg + 1) * 0.04))  # de första stegen har hastigheten 0 (cfg zero star)
        assert not self.tm.feat_decoder.mean_mode

        def f():
            tm, est = self.tm, self._est()
            mu = torch.cat((tm.lm_to_dit_proj(self.h_bas), tm.res_to_dit_proj(self.h_res)), -1)
            mu = torch.cat((mu, torch.zeros_like(mu))).view(2, -1, est.config.hidden_size)
            villkor = est.cond_proj(self.forra).expand(2, -1, -1)
            x = self.brus.transpose(1, 2)  # [1, P, D]
            for i in range(noll_steg, steg):
                inn = torch.cat([mu, emb[i].expand(2, 1, -1), villkor, est.in_proj(x).expand(2, -1, -1)], 1)
                h, _ = est.decoder(inn, is_causal=False)
                # plattas ut i originalets ordning (kanal, tid), så att summorna avrundas likadant
                v, u = est.out_proj(h[:, -x.shape[1]:]).transpose(1, 2).reshape(2, 1, -1)
                u = u * ((v * u).sum(1, keepdim=True) / ((u ** 2).sum(1, keepdim=True) + 1e-8))
                v = (u + self.cfg * (v - u)).view(1, x.shape[2], x.shape[1]).transpose(1, 2)
                x = x - dts[i] * v
            self.forra.copy_(x)
            self.slut.copy_(tm.stop_head(tm.stop_actn(tm.stop_proj(self.h_bas))).argmax(-1))
            self.ljud.copy_(self.avk(x.transpose(1, 2).float()))
        return f

    def _nasta(self):
        tm, tidigare = self.tm, self.alla < self.pos
        enc = getattr(tm, "_feat_encoder_raw", tm.feat_encoder)
        e = tm.enc_to_lm_proj(enc(self.forra.unsqueeze(1)))[0]
        y = tm.fsq_layer(self.bas(e, self.pos, tidigare))
        self.h_res.copy_(self.res(tm.fusion_concat_proj(torch.cat((y, e), -1)), self.pos, tidigare))
        self.h_bas.copy_(y)
        self.pos.add_(1)

    # ---- inspelning och prompt

    @torch.no_grad()
    def spela_in(self, steg):
        """Spelar in graferna för ett antal brussteg (görs vid uppstarten; bara prov använder andra antal)."""
        if steg in self.g_ljud:
            return
        self.aktiv = None  # inspelningen skriver i cachen
        self.pos.zero_()
        self.in_n.fill_(1)
        for h in HINKAR:
            if h not in self.g_prompt:
                self.pos.zero_()
                self.g_prompt[h] = _Graf(self._prompt(h), self.pool, self.kompilera and KOMPILERA_PROMPT)
        self.pos.zero_()
        self.g_ljud[steg] = _Graf(self._ljud(steg), self.pool, self.kompilera)
        if self.g_nasta is None:
            self.g_nasta = _Graf(self._nasta, self.pool, self.kompilera)

    def _mata(self, x, ar_ljud):
        """Kör inbäddningarna x [n, c] genom båda språkmodellerna från self.pos och framåt."""
        for i in range(0, len(x), HINKAR[-1]):
            d = x[i:i + HINKAR[-1]]
            n = len(d)
            hink = next(h for h in HINKAR if h >= n)
            self.in_x[:hink].zero_()
            self.in_ljud[:hink].zero_()
            self.in_x[:n].copy_(d)
            self.in_ljud[:n].copy_(ar_ljud[i:i + n])
            self.in_n.fill_(n)
            self.g_prompt[hink]()

    def _text(self, ids):
        return self.tm.base_lm.embed_tokens(torch.tensor(ids, dtype=torch.long, device=self.dev))

    def _ljudbadd(self, feat):
        tm = self.tm
        enc = getattr(tm, "_feat_encoder_raw", tm.feat_encoder)
        return tm.enc_to_lm_proj(enc(feat[None].to(self.dev, self.dtype)))[0]

    def _rost(self, nyckel, cache):
        """Förbereder en röst: [röstklipp][promptens text] genom modellerna, och promptens ljud som inbäddningar."""
        tm, cache = self.tm, cache or {}
        delar, ljud = [], []
        if "ref_audio_feat" in cache:
            b = self._ljudbadd(cache["ref_audio_feat"])
            delar = [self._text([tm.ref_audio_start_token]), b, self._text([tm.ref_audio_end_token])]
            ljud = [0] + [1] * len(b) + [0]
        text = cache.get("prompt_text", "")
        ids = list(tm.text_tokenizer(text)) if text else []
        r = {"text": text, "ids": ids, "ref": len(ljud), "svans": None,
             "forra": torch.zeros_like(self.forra)}
        if "audio_feat" in cache:
            r["svans"] = self._ljudbadd(cache["audio_feat"])
            r["forra"] = cache["audio_feat"][-1:].to(self.dev, self.dtype)
        if ids:
            delar.append(self._text(ids))
            ljud += [0] * len(ids)
        self.aktiv = None
        self.pos.zero_()
        if delar:
            self._mata(torch.cat(delar), torch.tensor(ljud, device=self.dev, dtype=self.dtype)[:, None])
        n = len(ljud)
        assert n < KV // 2, f"röstprompten är för lång ({n} positioner)"
        r["kv"] = (self.bas.kv[:, :, :, :n].clone(), self.res.kv[:, :, :, :n].clone())
        self.roster[nyckel] = r

    def glom(self):
        """Efter ett viktbyte (LoRA av/på) gäller inte de sparade prompterna."""
        self.roster.clear()
        self.aktiv = None

    # ---- tal

    @torch.no_grad()
    def tala(self, text, nyckel, cache, steg, cfg, min_len=2, max_len=4096):
        """Ger ljudbitar om 160 ms (float32, 24 kHz). cache är build_prompt_cache:s svar eller None (egen röst)."""
        tm = self.tm
        self.spela_in(steg)
        if nyckel not in self.roster:
            self._rost(nyckel, cache)
        r = self.roster[nyckel]
        ids = list(tm.text_tokenizer(r["text"] + text)) + [tm.audio_start_token]
        lika = 0  # skarven mellan prompten och texten kan delas upp annorlunda i ord
        while lika < len(r["ids"]) and ids[lika] == r["ids"][lika]:
            lika += 1
        start = r["ref"] + lika
        if self.aktiv != nyckel:
            for lm, kv in zip((self.bas, self.res), r["kv"]):
                lm.kv[:, :, :, :kv.shape[3]].copy_(kv)
        # Prompten skrivs från start och framåt. Delades skarven annorlunda är slutet av den sparade delen överskrivet.
        self.aktiv = nyckel if lika == len(r["ids"]) else None
        x = self._text(ids[lika:])
        ar_ljud = torch.zeros(len(x) + (0 if r["svans"] is None else len(r["svans"])), 1, dtype=self.dtype, device=self.dev)
        if r["svans"] is not None:
            ar_ljud[len(x):] = 1
            x = torch.cat([x, r["svans"]])
        plats = KV - start - len(x)
        assert plats > HINKAR[-1], f"texten är för lång ({len(ids)} tecken i modellen)"
        self.pos.fill_(start)
        self._mata(x, ar_ljud)
        self.forra.copy_(r["forra"])
        self.cfg.fill_(cfg)
        self.avk.nollstall()
        for i in range(min(int(len(tm.text_tokenizer(text)) * 6.0 + 10), max_len, plats)):
            self.brus.copy_(torch.randn(self.brus.shape, device=self.dev, dtype=self.dtype))
            self.g_ljud[steg]()
            self.ljud_cpu.copy_(self.ljud, non_blocking=True)
            self.slut_cpu.copy_(self.slut, non_blocking=True)
            if self.cuda:
                klar = torch.cuda.Event()
                klar.record()
                self.g_nasta()  # i kö bakom ljudet
                klar.synchronize()
            ut, slut = self.ljud_cpu.numpy().copy(), i > min_len and int(self.slut_cpu[0]) == 1
            yield np.asarray(ut, np.float32)
            if slut:
                return
            if not self.cuda:
                self.g_nasta()
            elif LUFT_MS and i >= LUFT_EFTER:
                klar.record()
                klar.synchronize()
                time.sleep(LUFT_MS / 1000)
