"""Röstens ljudavkodare i TensorRT mot dagens CUDA-graf: tid, minne och ljudfel mot fp32 på ett riktigt röstklipp.

  python prov_trt.py <ljudklipp.wav> fp32|fp16
Laddar bara avkodaren (inte språkmodellerna), så det ryms bredvid tvillingen.
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vox_snabb as vx  # noqa: E402


class _L(nn.Module):
    """_Conv/_ConvUpp med läget som in- och utdata (del av en gemensam vektor) i stället för en buffert."""

    def __init__(self, inre, delat, i):
        super().__init__()
        self.m, self.delat, self.i, self.upp = inre.m, delat, i, isinstance(inre, vx._ConvUpp)
        self.n = inre.ram if self.upp else inre.kant
        self.trim = inre.trim if self.upp else 0

    def forward(self, x):
        m = self.m
        if self.n:
            x = torch.cat([self.delat["in"][self.i], x], -1)
            self.delat["ut"][self.i] = x[..., x.shape[-1] - self.n:]
        if self.upp:
            y = torch.nn.functional.conv_transpose1d(x, m.weight, m.bias, m.stride, 0, 0, m.groups, m.dilation)
            return y[..., self.n * m.stride[0]: y.shape[-1] - self.trim]
        return torch.nn.functional.conv1d(x, m.weight, m.bias, m.stride, 0, m.dilation, m.groups)


class Ren(nn.Module):
    """Avkodaren utan sidoeffekter: (z, läge) -> (ljud 24 kHz, nytt läge)."""

    def __init__(self, avk):
        super().__init__()
        self.avk, self.delat, self.former = avk, {}, []
        self._byt(avk.dec)
        self.former.append((1, 1, 40))
        self.langd = sum(a * b * c for a, b, c in self.former)

    def _byt(self, mod):
        for namn, b in list(mod.named_children()):
            if isinstance(b, (vx._Conv, vx._ConvUpp)):
                setattr(mod, namn, _L(b, self.delat, len(self.former)))
                if hasattr(b, "lage"):
                    self.former.append(tuple(b.lage.shape))
            else:
                self._byt(b)

    def forward(self, z, lage):
        inn, p = [], 0
        for f in self.former:
            n = f[0] * f[1] * f[2]
            inn.append(lage[p:p + n].reshape(f))
            p += n
        self.delat["in"], self.delat["ut"] = inn, [None] * len(inn)
        x = torch.cat([inn[-1], self.avk.ljud48(z)], -1)
        ut = self.delat["ut"]
        ut[-1] = x[..., x.shape[-1] - 40:]
        y = torch.nn.functional.conv1d(x, self.avk.fir, stride=2).flatten()
        return y, torch.cat([u.flatten() for u in ut])


def ledigt():
    return torch.cuda.mem_get_info()[0] / 2**20


def tid(f, n=200):
    """ms per ljudbit, med väntan efter varje (så som rösten används)."""
    t = []
    for _ in range(n + 20):
        torch.cuda.synchronize()
        a = time.perf_counter()
        f()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - a) * 1000)
    return {"median": round(float(np.median(t[20:])), 2), "p95": round(float(np.percentile(t[20:], 95)), 2)}


def snr(ref, x):
    return round(float(10 * np.log10((ref ** 2).sum() / max(((ref - x) ** 2).sum(), 1e-20))), 1)


@torch.no_grad()
def main():
    import librosa
    from voxcpm.modules.audiovae import AudioVAEConfigV2, AudioVAEV2
    torch.cuda.set_per_process_memory_fraction(0.08)  # ~2,5 GB, tvillingen kör bredvid
    prec = {"fp32": torch.float32, "fp16": torch.float16}[sys.argv[2]]
    mapp = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots/*/"))[0]
    k = json.load(open(mapp + "config.json", encoding="utf-8")).get("audio_vae_config")
    vae = AudioVAEV2(config=AudioVAEConfigV2(**k)) if k else AudioVAEV2()
    sd = torch.load(mapp + "audiovae.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(sd.get("state_dict", sd))
    vae = vae.float().eval()
    w = torch.tensor(librosa.load(sys.argv[1], sr=vae.sample_rate)[0])[None]
    z = vae.encode(w, vae.sample_rate).cuda()
    bitar = [z[..., i:i + 4].contiguous() for i in range(0, z.shape[-1] - 3, 4)]
    vae.encoder = None
    vae.cuda()
    avk = vx.Avkodare(vae).eval()

    def kor(steg):
        return torch.cat([steg(b).clone() for b in bitar]).float().cpu().numpy()
    avk.nollstall()
    ref = kor(avk)
    print("ljudbitar", len(bitar), "toppvärde", round(float(np.abs(ref).max()), 3), flush=True)

    zin, ut = bitar[0].clone(), torch.zeros(3840, device="cuda")
    a = ledigt()
    g = vx._Graf(lambda: ut.copy_(avk(zin)), torch.cuda.graph_pool_handle(), True)
    print("i dag (kompilerad graf)", tid(g), f"minne {a - ledigt():.0f} MB", flush=True)

    def graf_steg(b):
        zin.copy_(b)
        g()
        return ut
    avk.nollstall()
    print("  SNR mot fp32 utan graf", snr(ref, kor(graf_steg)), "dB", flush=True)

    ren = Ren(avk).eval()
    lage = torch.zeros(ren.langd, device="cuda")

    def stegare(f):
        lage.zero_()

        def s(b):
            y, ny = f(b, lage)
            lage.copy_(ny)
            return y
        return s
    print("utan sidoeffekter: SNR", snr(ref, kor(stegare(ren))), "dB, läge", ren.langd, "tal", flush=True)

    import torch_tensorrt as tt
    torch.cuda.empty_cache()
    a, t0 = ledigt(), time.time()
    trt = tt.compile(ren, ir="dynamo", inputs=[zin, lage], enabled_precisions={prec}, use_explicit_typing=False,
                     min_block_size=1, optimization_level=5, truncate_double=True, workspace_size=1 << 30)
    print(f"TensorRT {sys.argv[2]} byggd på {time.time() - t0:.0f} s, delar:",
          [n for n, _ in trt.named_children()], flush=True)
    ljud = kor(stegare(trt))
    print("  SNR mot fp32", snr(ref, ljud), "dB", "ogiltiga tal:", int((~np.isfinite(ljud)).sum()), flush=True)
    s = stegare(trt)
    print("  TensorRT", tid(lambda: s(zin)), f"minne {a - ledigt():.0f} MB", flush=True)
    print("  i dag igen", tid(g), flush=True)


if __name__ == "__main__":
    main()
