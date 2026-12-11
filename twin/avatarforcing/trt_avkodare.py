"""Ansiktets bildavkodare (_dec_flode: rörelselatenter -> bild + rörelsefält) i TensorRT, jämförd med PyTorch.

Avkodaren tar ~38 av ~70 ms per block (profilera.py, AF_TID=1). Här byggs en TensorRT-motor (torch_tensorrt, dynamo)
med källbildens särdrag inbakade, och bild och tid jämförs mot dagens väg (bf16 under autocast).

  ..\\gpu\\.venv\\Scripts\\python.exe trt_avkodare.py [--prec fp16|bf16|fp32]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402


class Avkodare(torch.nn.Module):
    """_dec_flode som modul: källbildens särdrag (feats10) och stilvektorn (s_r) är konstanter."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.dec = m.G.motion_autoencoder.dec

    def forward(self, lat10, f0, f1, f2, f3, f4, f5, f6):  # (export klarar inte *args)
        feats1 = (f0, f1, f2, f3, f4, f5, f6)
        # källbildens särdrag som indata (en uppsättning, upprepas här): som konstanter förberäknade TensorRT dem
        # tio gånger i fp32 och motorn blev 959 MB
        n = lat10.shape[1]
        return self.m._dec_flode(lat10, [f.expand(n, -1, -1, -1) for f in feats1])


def ladda(m, bild_hash: str):
    """TensorRT-motorn för m:s källbild: från disk om den finns (private/trt/, gitignorerat: källbildens särdrag är
    inbakade), annars byggs den (~80 s) och sparas. -> anropbar lat10 (1,10,D) float32 -> (bild, rörelsefält)."""
    import tensorrt
    import torch_tensorrt as tt
    import graf
    graf.lappa_modconv()  # fasta faltningsvikter (krävs för bygget, samma resultat)
    kat = HERE / "private" / "trt"
    kat.mkdir(parents=True, exist_ok=True)
    blk = "" if am.BLOCK == 10 else f"_b{am.BLOCK}"  # motorn har fast blocklängd: 5 och 10 får egna filer
    fil = kat / f"avkodare3_{bild_hash}{blk}_trt{tensorrt.__version__}_{torch.cuda.get_device_name().replace(' ', '')}.ep"
    lat = m.idle_lat[:, :am.BLOCK].float() if hasattr(m, "idle_lat") else torch.zeros(
        1, am.BLOCK, m.s_r.shape[-1], device="cuda")
    f1 = [f.float().contiguous() for f in m.feats1]
    t0 = time.time()
    if fil.exists():
        trt = tt.load(str(fil)).module()
        print(f"TensorRT-avkodaren laddad från disk på {time.time() - t0:.1f} s", flush=True)
        return lambda lat10: trt(lat10, *f1)
    # Bygget görs på en kopia av avkodaren: torch_tensorrt kan lämna vikterna som tensorunderklasser, och då kraschade
    # den vanliga avkodaren i samma process efteråt (".numpy() is not supported for tensor subclasses", 2026-12-11).
    import copy
    dec_orig = m.G.motion_autoencoder
    dec = m.G.motion_autoencoder = copy.deepcopy(dec_orig)
    dtyp = next(dec.parameters()).dtype
    s_r = m.s_r
    with torch.no_grad():
        dec.float()
        m.s_r = s_r.float()
        try:
            trt = tt.compile(Avkodare(m).eval(), ir="dynamo", inputs=[lat, *f1], enabled_precisions={torch.float16},
                             use_explicit_typing=False, min_block_size=1, optimization_level=5,
                             truncate_double=True, workspace_size=4 << 30)
            tt.save(trt, str(fil), inputs=[lat, *f1], output_format="exported_program")
        finally:
            dec.to(dtyp)
            dec.dec.direction.float()
            m.s_r = s_r
            m.G.motion_autoencoder = dec_orig
            del dec
            torch.cuda.empty_cache()
    print(f"TensorRT-avkodaren byggd och sparad på {time.time() - t0:.0f} s", flush=True)
    trt = tt.load(str(fil)).module()
    fn = lambda lat10: trt(lat10, *f1)  # noqa: E731
    # Direkt efter bygget i samma process kan motorns utdata bli en tensorunderklass som inte går att läsa till
    # processorn (".numpy() is not supported for tensor subclasses", 2026-12-11 med AF_BLOCK=5): då PyTorch-avkodaren
    # den här gången, och nästa start laddar den sparade motorn från disk (det fungerar).
    try:
        with torch.no_grad():
            o = fn(lat)
        (o[0] if isinstance(o, (tuple, list)) else o).float().cpu().numpy()
    except RuntimeError as e:
        print(f"TensorRT-avkodaren nybyggd men går inte att läsa i den här processen ({e}); PyTorch nu, "
              "motorn från disk vid nästa start", flush=True)
        return None
    return fn


def tid(fn, n=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def psnr(a, b):
    mse = ((a.float() - b.float()) ** 2).mean().item()
    return 10 * np.log10(4 / max(mse, 1e-12))  # bilder i [-1, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prec", default="fp16")
    a = ap.parse_args()
    import torch_tensorrt as tt
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    rng = torch.Generator(device="cuda").manual_seed(0)
    lat = (m.idle_lat[:, :am.BLOCK] + 0.05 * torch.randn(m.idle_lat[:, :am.BLOCK].shape, generator=rng,
                                                             device="cuda")).float()
    import graf
    with torch.no_grad():
        with m._ac():
            ref_img, ref_flow = m._dec_flode(lat)  # dagens väg
        t_pt = tid(lambda: _ac_call(m, lat))
        graf.lappa_modconv()
        with m._ac():
            ny_img, _ = m._dec_flode(lat)
        print(f"PyTorch bf16, fasta vikter: {tid(lambda: _ac_call(m, lat)):.1f} ms (förut {t_pt:.1f}), "
              f"PSNR mot förut {psnr(ny_img, ref_img):.1f} dB", flush=True)
        # referens i fp32 (hur nära dagens bf16 ligger sanningen)
        dec = m.G.motion_autoencoder
        dec.float()
        s_r, f10 = m.s_r, m.feats10
        m.s_r = m.s_r.float()
        m.feats10 = [f.float() for f in m.feats10]
        fp_img, fp_flow = m._dec_flode(lat)
        print(f"PyTorch bf16 (idag): {t_pt:.1f} ms, PSNR mot fp32 {psnr(ref_img, fp_img):.1f} dB", flush=True)

        prec = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.prec]
        t0 = time.time()
        trt = tt.compile(Avkodare(m).eval(), ir="dynamo", inputs=[lat], enabled_precisions={prec},
                         use_explicit_typing=False, min_block_size=1, optimization_level=5,
                         truncate_double=True, workspace_size=4 << 30)
        print(f"TensorRT-motorn byggd på {time.time() - t0:.0f} s", flush=True)
        img, flow = trt(lat)
        t_trt = tid(lambda: trt(lat))
        print(f"TensorRT {a.prec}: {t_trt:.1f} ms, bild PSNR mot fp32 {psnr(img, fp_img):.1f} dB, mot idag "
              f"{psnr(img, ref_img):.1f} dB, rörelsefält max fel {(flow.float() - fp_flow).abs().max().item():.4f}",
              flush=True)
        print(f"grafikminne max {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


def _ac_call(m, lat):
    with m._ac():
        return m._dec_flode(lat)


if __name__ == "__main__":
    main()
