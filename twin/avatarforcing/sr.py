"""Uppskalning av Avatar Forcings bilder (modellen ritar i 512x512): Real-ESRGAN realesr-general-x4v3 (SRVGGNetCompact,
BSD-3, xinntao/Real-ESRGAN), liten nog för realtid. Vikterna: private/sr/realesr-general-x4v3.pth (hämtas från
https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth).
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

VIKTER = Path(__file__).resolve().parent / "private" / "sr" / "realesr-general-x4v3.pth"
BLAND = 0.5  # andel uppskalad bild; resten bikubisk. Ren uppskalning gjorde huden slät och plastig (fräknar och porer
             # försvann), hälften av varje gav skarpare ögon och konturer med huden kvar (jämfört i private/sr_jamfor2.jpg)


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


_M = None


def modell():
    global _M
    if _M is None:
        m = SRVGGNetCompact()
        m.load_state_dict(torch.load(VIKTER, map_location="cpu", weights_only=True)["params"])
        _M = m.eval().half().cuda().to(memory_format=torch.channels_last)  # 6,6 ms/bild mot 9,5
    return _M


# Munnens egen uppskalare (munforb_trana.py): samma nät, finjusterat på Robins riktiga mun. AF_MUNSR_VIKTER = sökväg
# till vikterna; tomt = Real-ESRGAN som den är.
MUN_VIKTER = __import__("os").environ.get("AF_MUNSR_VIKTER", "")
_MUN = None


def modell_mun():
    global _MUN
    if not MUN_VIKTER or not Path(MUN_VIKTER).exists():
        return modell()
    if _MUN is None:
        m = SRVGGNetCompact()
        m.load_state_dict(torch.load(MUN_VIKTER, map_location="cpu", weights_only=False)["params"])
        _MUN = m.eval().half().cuda().to(memory_format=torch.channels_last)
        print(f"munnens uppskalare: {Path(MUN_VIKTER).name}", flush=True)
    return _MUN


# Munnens uppskalare i TensorRT (C12 i research/nattplan-latens-2026-12-06.md): en motor per munrutans form (fast i en
# Motor: 10 bilder i 512-bildens munruta). 4,3 ms per block i PyTorch fp16. AF_MUNSR_TRT=0 kör PyTorch.
MUN_TRT = __import__("os").environ.get("AF_MUNSR_TRT", "1") == "1"
_MUN_TRT: dict = {}


def forbered_mun_trt(form: tuple) -> bool:
    """Laddar (eller bygger, ~1 min, och sparar i private/trt/, gitignorerat) TensorRT-motorn för indata av formen
    (N,3,h,w). Anropas när motorn startar, aldrig under en grafinspelning. -> om motorn finns."""
    if not MUN_TRT or form in _MUN_TRT:
        return form in _MUN_TRT
    import time
    try:
        import tensorrt
        import torch_tensorrt as tt
        namn = Path(MUN_VIKTER).stem if MUN_VIKTER and Path(MUN_VIKTER).exists() else "x4v3"
        kat = Path(__file__).resolve().parent / "private" / "trt"
        kat.mkdir(parents=True, exist_ok=True)
        fil = kat / (f"munsr_{namn}_{'x'.join(map(str, form))}_trt{tensorrt.__version__}_"
                     f"{torch.cuda.get_device_name().replace(' ', '')}.ep")
        x = torch.rand(form, device="cuda").half().contiguous(memory_format=torch.channels_last)
        t0 = time.time()
        if not fil.exists():
            mod = modell_mun()
            trt = tt.compile(mod, ir="dynamo", inputs=[x], enabled_precisions={torch.float16},
                             use_explicit_typing=False, min_block_size=1, optimization_level=5, workspace_size=2 << 30)
            tt.save(trt, str(fil), inputs=[x], output_format="exported_program")
            print(f"munnens uppskalare i TensorRT byggd på {time.time() - t0:.0f} s", flush=True)
        trt = tt.load(str(fil)).module()
        with torch.no_grad():
            fel = (trt(x).float() - modell_mun()(x).float()).abs().max().item()
        print(f"munnens uppskalare i TensorRT {form}: laddad på {time.time() - t0:.1f} s, största avvikelse "
              f"mot PyTorch {fel:.4f}", flush=True)
        _MUN_TRT[form] = trt
        return True
    except Exception as e:  # noqa: BLE001 - PyTorch-vägen fungerar alltid
        print(f"munnens uppskalare i TensorRT gick inte ({type(e).__name__}: {e}), kör PyTorch", flush=True)
        _MUN_TRT[form] = None
        return False


def _mun(x: torch.Tensor) -> torch.Tensor:
    trt = _MUN_TRT.get(tuple(x.shape))
    return trt(x) if trt is not None else modell_mun()(x)


@torch.no_grad()
def skala(img: torch.Tensor, ut: int) -> torch.Tensor:
    """img (N,3,H,W) i [-1,1] -> (N,3,ut,ut) i [-1,1], via 4x uppskalning och sedan ner till ut (skarpare än bilinjär)."""
    x = ((img.float() + 1) / 2).clamp(0, 1)
    with torch.autocast("cuda", enabled=False):
        y = modell()(x.half().contiguous(memory_format=torch.channels_last)).float()
    y = F.interpolate(y, size=(ut, ut), mode="area")
    if BLAND < 1:
        y = BLAND * y + (1 - BLAND) * F.interpolate(x, size=(ut, ut), mode="bicubic", align_corners=False)
    return y.clamp(0, 1) * 2 - 1


@torch.no_grad()
def skala_rekt(img: torch.Tensor, hw: tuple, bland: float = BLAND) -> torch.Tensor:
    """Som skala, men för ett rektangulärt utsnitt: img (N,3,h,w) i [-1,1] -> (N,3,H,W) med hw = (W, H)."""
    x = ((img.float() + 1) / 2).clamp(0, 1)
    with torch.autocast("cuda", enabled=False):
        y = _mun(x.half().contiguous(memory_format=torch.channels_last)).float()
    y = F.interpolate(y, size=(hw[1], hw[0]), mode="area")
    if bland < 1:
        y = bland * y + (1 - bland) * F.interpolate(x, size=(hw[1], hw[0]), mode="bicubic", align_corners=False)
    return y.clamp(0, 1) * 2 - 1
