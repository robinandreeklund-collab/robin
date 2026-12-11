"""KB-Whisper large som strömmande taltolk: samma modell och samma text som full girig avkodning, men varje pass kontrollerar
förra passets text i ett enda steg och skriver bara det som är nytt.

faster-whisper (CTranslate2) skriver om hela meningen ett token i taget i varje pass (ca 9 ms per token i Windows, 160-240 ms
per pass); kodaren tar bara 30 ms. Här: kodaren som en CUDA-graf, förra texten som utkast (godkänns så långt modellen själv
hade skrivit samma sak), och resten token för token som en CUDA-graf. Ett utkast kan aldrig ändra resultatet."""
import json
import threading
import time
from pathlib import Path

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

N_MEL, N_LJUD = 3000, 480000
# Kontrollsteget (prompten och förra texten på en gång) som en graf per längd; kortare fylls ut. Utan graf tog det ~25 ms, nästan
# bara anrop från processorn.
LANGDER = (8, 16, 32, 64, 96, 128, 160, 192, 256)


def mapp() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("KBLab/kb-whisper-large", local_files_only=True, allow_patterns=[
        "model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "preprocessor_config.json"]))


class KBStrom:
    def __init__(self, vokabular: str = "", namn: list[str] = (), dev: str = "cuda", grafer: bool = True):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        p = mapp()
        c = json.loads((p / "config.json").read_text(encoding="utf-8"))
        g = json.loads((p / "generation_config.json").read_text(encoding="utf-8"))
        self.L, self.H, self.D, self.mel_n = c["decoder_layers"], c["decoder_attention_heads"], c["d_model"], c["num_mel_bins"]
        self.EL = c["encoder_layers"]
        self.hd, self.T = self.D // self.H, c["max_target_positions"]
        self.dev, self.las = dev, threading.Lock()
        self.tok = Tokenizer.from_file(str(p / "tokenizer.json"))
        self.tok.model.dropout = None  # filen har kvar träningens slump (0,2): ordlistans namn delades annars upp olika vid varje start
        sd = load_file(str(p / "model.safetensors"), device=dev)
        self.w = {k.removeprefix("model."): v.to(torch.float16) for k, v in sd.items()}
        del sd
        t = self.tok.token_to_id
        self.eot = t("<|endoftext|>")
        self.sot = [t(x) for x in ("<|startoftranscript|>", "<|sv|>", "<|transcribe|>", "<|notimestamps|>")]
        self.prev = t("<|startofprev|>")
        self.vokabular = self.tok.encode(" " + vokabular.strip(), add_special_tokens=False).ids if vokabular else []
        # Namnstöd: har modellen börjat på ett namn får namnets nästa token ett litet tillägg. Fem
        # parallella spår (beam 5) stavade namnen rätt, ett spår fel. Första tokenet får aldrig tillägg.
        self.namn = [self.tok.encode(" " + x, add_special_tokens=False).ids for x in namn]
        V = self.w["decoder.embed_tokens.weight"].shape[0]
        self.sparr = torch.zeros(V, dtype=torch.float16, device=dev)
        self.sparr[[x for x in (g.get("suppress_tokens") or []) if x < V]] = -torch.inf
        self.sparr[self.eot + 1:] = -torch.inf  # inga specialtoken eller tidsmärken i texten
        self.sparr0 = self.sparr.clone()
        self.sparr0[[t("Ġ"), self.eot]] = -torch.inf
        self.fonster = torch.hann_window(400, device=dev)
        self.filter = self._melfilter().to(dev)
        self.k = torch.zeros(self.L, 1, self.H, self.T, self.hd, dtype=torch.float16, device=dev)
        self.v = torch.zeros_like(self.k)
        self.xk = torch.zeros(self.L, 1, self.H, 1500, self.hd, dtype=torch.float16, device=dev)
        self.xv = torch.zeros_like(self.xk)
        self.causal = torch.ones(self.T, self.T, dtype=torch.bool, device=dev).tril()
        self.in_mel = torch.zeros(1, self.mel_n, N_MEL, dtype=torch.float16, device=dev)
        self.in_id = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.in_pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.g_enc = self.g_steg = None
        if grafer:
            self._bygg_grafer()

    def _melfilter(self):
        from transformers.audio_utils import mel_filter_bank
        return torch.tensor(mel_filter_bank(201, self.mel_n, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney").T,
                            dtype=torch.float32)

    # ---------------- nätet ----------------
    def _lin(self, n, x):
        return F.linear(x, self.w[n + ".weight"], self.w.get(n + ".bias"))

    def _ln(self, n, x):
        return F.layer_norm(x, (self.D,), self.w[n + ".weight"], self.w[n + ".bias"])

    def _hv(self, x):
        return x.view(1, -1, self.H, self.hd).transpose(1, 2)

    def mel(self, ljud: np.ndarray) -> torch.Tensor:
        x = torch.zeros(N_LJUD, device=self.dev)
        a = torch.from_numpy(np.ascontiguousarray(ljud[-N_LJUD:], np.float32)).to(self.dev)
        x[: len(a)] = a
        s = torch.stft(x, 400, 160, window=self.fonster, return_complex=True)[..., :-1].abs() ** 2
        m = torch.clamp(self.filter @ s, min=1e-10).log10()
        return ((torch.maximum(m, m.max() - 8.0) + 4.0) / 4.0)[None].to(torch.float16)

    def _koda(self, m):
        w = self.w
        x = F.gelu(F.conv1d(m, w["encoder.conv1.weight"], w["encoder.conv1.bias"], padding=1))
        x = F.gelu(F.conv1d(x, w["encoder.conv2.weight"], w["encoder.conv2.bias"], stride=2, padding=1))
        x = x.transpose(1, 2) + w["encoder.embed_positions.weight"]
        for i in range(self.EL):
            p = f"encoder.layers.{i}."
            h = self._ln(p + "self_attn_layer_norm", x)
            a = F.scaled_dot_product_attention(*(self._hv(self._lin(p + f"self_attn.{q}_proj", h)) for q in "qkv"))
            x = x + self._lin(p + "self_attn.out_proj", a.transpose(1, 2).reshape(1, -1, self.D))
            x = x + self._lin(p + "fc2", F.gelu(self._lin(p + "fc1", self._ln(p + "final_layer_norm", x))))
        x = self._ln("encoder.layer_norm", x)
        for i in range(self.L):  # korsuppmärksamhetens nycklar, en gång per pass
            p = f"decoder.layers.{i}.encoder_attn."
            self.xk[i].copy_(self._hv(self._lin(p + "k_proj", x)))
            self.xv[i].copy_(self._hv(self._lin(p + "v_proj", x)))

    def _avkoda(self, ids, pos, mask):
        """ids [1, n] på platserna pos [n]; mask [n, T] över hela cachen (fast storlek, så att steget blir en graf)."""
        x = F.embedding(ids, self.w["decoder.embed_tokens.weight"]) + self.w["decoder.embed_positions.weight"][pos]
        for i in range(self.L):
            p = f"decoder.layers.{i}."
            h = self._ln(p + "self_attn_layer_norm", x)
            q, k, v = (self._hv(self._lin(p + f"self_attn.{n}_proj", h)) for n in "qkv")
            self.k[i].index_copy_(2, pos, k)
            self.v[i].index_copy_(2, pos, v)
            a = F.scaled_dot_product_attention(q, self.k[i], self.v[i], attn_mask=mask)
            x = x + self._lin(p + "self_attn.out_proj", a.transpose(1, 2).reshape(1, -1, self.D))
            q = self._hv(self._lin(p + "encoder_attn.q_proj", self._ln(p + "encoder_attn_layer_norm", x)))
            a = F.scaled_dot_product_attention(q, self.xk[i], self.xv[i])
            x = x + self._lin(p + "encoder_attn.out_proj", a.transpose(1, 2).reshape(1, -1, self.D))
            x = x + self._lin(p + "fc2", F.gelu(self._lin(p + "fc1", self._ln(p + "final_layer_norm", x))))
        return F.linear(self._ln("decoder.layer_norm", x), self.w["decoder.embed_tokens.weight"])[0]

    @torch.no_grad()
    def _bygg_grafer(self):
        self.g_enc, self.g_steg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        for graf, f in ((self.g_enc, lambda: self._koda(self.in_mel)),
                        (self.g_steg, lambda: (self._avkoda(self.in_id, self.in_pos, self.causal[self.in_pos]) + self.sparr))):
            for _ in range(2):
                f()
            torch.cuda.synchronize()
            with torch.cuda.graph(graf, stream=_fangst()):
                ut = f()
        self.ut_steg = ut
        self.g_flera = {}
        for n in reversed(LANGDER):  # störst först: de mindre ryms i samma minne
            ids, pos = torch.zeros(1, n, dtype=torch.long, device=self.dev), torch.arange(n, device=self.dev)
            self._avkoda(ids, pos, self.causal[pos])
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.g_steg.pool(), stream=_fangst()):
                lg = self._avkoda(ids, pos, self.causal[pos])
            self.g_flera[n] = (g, ids, pos, lg)

    def _flera(self, bit: list[int], n: int) -> torch.Tensor:
        """Logits för tokenen i bit på platserna n och framåt. Utfyllnaden hamnar på platser efter dem: den syns inte för dem
        (masken) och skrivs över innan någon senare token läser där."""
        L = next((x for x in LANGDER if x >= len(bit) and n + x <= self.T), None) if self.g_enc else None
        if L is None:
            pos = torch.arange(n, n + len(bit), device=self.dev)
            return self._avkoda(torch.tensor([bit], device=self.dev), pos, self.causal[pos])
        g, ids, pos, lg = self.g_flera[L]
        ids.copy_(torch.tensor([bit + [self.eot] * (L - len(bit))]))
        torch.arange(n, n + L, out=pos)
        g.replay()
        return lg[: len(bit)]

    NAMN_TILLAGG = 3.0

    def _stod(self, rad, fore: list[int]):
        """Lägger namnstödet på en rad logits, givet tokenen före."""
        for f in self.namn:
            for k in range(min(len(f) - 1, len(fore)), 0, -1):
                if fore[-k:] == f[:k]:
                    rad[f[k]] += self.NAMN_TILLAGG
                    break

    # ---------------- ett pass ----------------
    @torch.no_grad()
    def tolka(self, ljud: np.ndarray, utkast: list[int] = (), fore: str = "", max_nya: int = 180) -> list[int]:
        """Textens token för ljudet (16 kHz, högst 30 s). utkast: förra passets token. fore: redan låst text (sammanhang)."""
        with self.las:
            t0 = time.perf_counter()
            m = self.mel(ljud)
            if self.g_enc:
                self.in_mel.copy_(m)
                self.g_enc.replay()
            else:
                self._koda(m)
            ram = (self.vokabular + (self.tok.encode(" " + fore.strip(), add_special_tokens=False).ids if fore else []))[-200:]
            prompt = ([self.prev] + ram if ram else []) + self.sot
            utkast, ut, steg = list(utkast), [], 0
            n, nasta = 0, prompt  # n: så många platser i cachen som gäller
            while True:
                kand = utkast if n == 0 or len(utkast) > 1 else []
                if kand or len(nasta) > 1:  # flera på en gång: prompten och/eller ett utkast att kontrollera
                    kand = kand[: self.T - n - len(nasta) - 1]
                    bit = nasta + kand
                    lg = self._flera(bit, n)[len(nasta) - 1:] + self.sparr
                    if not ut:
                        lg[0] += self.sparr0
                    for r in range(len(lg)):
                        self._stod(lg[r], ut + kand[:r])
                    val = lg.argmax(-1).tolist()
                    k = 0
                    while k < len(kand) and val[k] == kand[k]:
                        k += 1
                    ut += kand[:k]
                    n += len(nasta) + k
                    t = val[k]
                    # ett ord byttes eller kom till: fortsätt med utkastet där samma token återkommer
                    rest = kand[k:]
                    j = next((j for j in range(min(len(rest), 6)) if rest[j] == t), None)
                    utkast = rest[j + 1:] if j is not None else (rest[1:] if len(rest) > 3 and k else [])
                else:
                    self.in_id.fill_(nasta[0]), self.in_pos.fill_(n)
                    if self.g_steg:
                        self.g_steg.replay()
                        rad = self.ut_steg[0]
                    else:
                        rad = (self._avkoda(self.in_id, self.in_pos, self.causal[self.in_pos]) + self.sparr)[0]
                    self._stod(rad, ut)
                    t = int(rad.argmax())
                    n += 1
                steg += 1
                if t == self.eot or len(ut) >= max_nya or n >= self.T - 2:
                    break
                ut.append(t)
                nasta = [t]
            self.tid = {"ms": (time.perf_counter() - t0) * 1000, "steg": steg, "token": len(ut)}
            return ut

    def text(self, ids: list[int]) -> str:
        return self.tok.decode(ids).strip()


_NAMNFIL = Path(__file__).resolve().parents[2] / "brain" / "data" / "tolk_namn.txt"  # privat (gitignorerad), ett namn per rad
NAMN = [x.strip() for x in _NAMNFIL.read_text(encoding="utf-8").splitlines() if x.strip()] if _NAMNFIL.exists() else []
