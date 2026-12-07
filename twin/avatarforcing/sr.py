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
        y = modell_mun()(x.half().contiguous(memory_format=torch.channels_last)).float()
    y = F.interpolate(y, size=(hw[1], hw[0]), mode="area")
    if bland < 1:
        y = bland * y + (1 - bland) * F.interpolate(x, size=(hw[1], hw[0]), mode="bicubic", align_corners=False)
    return y.clamp(0, 1) * 2 - 1
