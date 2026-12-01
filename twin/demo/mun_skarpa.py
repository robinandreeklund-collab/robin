"""Personlig munskärpning för MuseTalk: ett litet nät som tar MuseTalks avkodade ansiktsruta (256x256, suddig efter
VAE) till 512x512 med Robins riktiga detaljer (läppar, tänder, skäggstubb). Tränas bara på Robin
(mun_data.py), så det behöver inte kunna andra ansikten och kan vara litet och snabbt.

  .venv\\Scripts\\python.exe mun_skarpa.py train [--steg 20000]     -> private/mun_skarpa.pt
  .venv\\Scripts\\python.exe mun_skarpa.py prov                     -> jämförelsebild + siffror på reserverade bilder

Nätet: 64 kanaler, residualblock i 256 px, pixelshuffle x2, plus bikubisk genväg (lär bara skillnaden).
Förlust: L1 (munnen dubbelt) + VGG19-likhet (detaljer). Ingen spegling: Robins ansikte är inte symmetriskt.
Indata förstörs ytterligare under träningen (suddigare mun, som MuseTalks genererade mun).
"""
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE / "private" / "mun_data"
VIKTER = HERE / "private" / "mun_skarpa.pt"


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1)
        self.b = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + 0.2 * self.b(F.leaky_relu(self.a(x), 0.1))


class MunNet(nn.Module):
    def __init__(self, c=64, n=14):
        super().__init__()
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[Block(c) for _ in range(n)], nn.Conv2d(c, c, 3, padding=1))
        self.up = nn.Sequential(nn.Conv2d(c, c * 4, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.1),
                                nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x):  # x: (B, 3, 256, 256) i [-1, 1], BGR
        f = self.head(x)
        f = f + self.body(f)
        return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False) + self.up(f)


class VGG(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19
        f = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:27].eval()
        for p in f.parameters():
            p.requires_grad = False
        self.f = f
        self.lag = {8, 17, 26}  # relu2_2, relu3_4, relu4_4
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        def prep(x):
            return ((x.flip(1) + 1) / 2 - self.m) / self.s  # BGR -> RGB
        a, b, loss = prep(a), prep(b), 0.0
        for i, layer in enumerate(self.f):
            a, b = layer(a), layer(b)
            if i in self.lag:
                loss = loss + F.l1_loss(a, b)
        return loss


def munvikt(size, dev):
    w = torch.ones(1, 1, size, size, device=dev)
    w[:, :, int(size * 0.55):int(size * 0.92), int(size * 0.2):int(size * 0.8)] = 2.0  # munnen i MuseTalks ruta
    return w


def ladda():
    s = np.load(DATA / "skarp.npy", mmap_mode="r")
    u = np.load(DATA / "suddig.npy", mmap_mode="r")
    return s, u


def forstor(x):
    """Extra förstöring på GPU: ibland suddigare nedre halva (MuseTalks genererade mun är mjukare än VAE-vägen)."""
    b = x.shape[0]
    out = x.clone()
    for i in range(b):
        r = np.random.rand()
        if r < 0.6:
            sig = np.random.uniform(0.4, 1.6)
            k = int(sig * 3) * 2 + 1
            g = torch.exp(-((torch.arange(k, device=x.device) - k // 2) ** 2) / (2 * sig ** 2))
            g = (g / g.sum()).view(1, 1, 1, k)
            lo = out[i:i + 1, :, 128:]
            lo = F.conv2d(F.pad(lo, (k // 2, k // 2, 0, 0), mode="reflect"), g.expand(3, 1, 1, k), groups=3)
            lo = F.conv2d(F.pad(lo, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(3, 1, k, 1), groups=3)
            # mjuk övergång vid kanten (rad 128)
            t = torch.linspace(0, 1, 128, device=x.device).view(1, 1, 128, 1).clamp(0, 1) ** 0.5
            out[i:i + 1, :, 128:] = out[i:i + 1, :, 128:] * (1 - t) + lo * t
        if np.random.rand() < 0.3:
            s = np.random.uniform(0.6, 0.9)
            m = int(256 * s)
            out[i:i + 1] = F.interpolate(F.interpolate(out[i:i + 1], size=(m, m), mode="area"), size=(256, 256),
                                         mode="bilinear", align_corners=False)
    return out


def till_t(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1


def train(steg=20000, bs=8):
    dev = "cuda"
    s, u = ladda()
    n = len(s)
    nval = max(32, n // 20)
    idx = np.arange(n - nval)  # sista 5 % reserveras för provet (senare del av inspelningen)
    net = MunNet().to(dev)
    vgg = VGG().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steg, pct_start=0.03)
    w = munvikt(512, dev)
    print(f"{n} par ({nval} reserverade), {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parametrar", flush=True)
    t0 = time.time()
    for it in range(1, steg + 1):
        j = np.sort(np.random.choice(idx, bs, replace=False))
        x = forstor(till_t(u[j], dev))
        y = till_t(s[j], dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x)
            l1 = (torch.abs(p.float() - y) * w).mean()
            lp = vgg(p.float(), y)
            loss = l1 + 0.05 * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0:
            print(f"steg {it}: L1 {l1.item():.4f} VGG {lp.item():.3f} ({(time.time() - t0) / it * 1000:.0f} ms/steg)", flush=True)
        if it % 5000 == 0 or it == steg:
            torch.save(net.state_dict(), VIKTER)
    print(f"klart: {VIKTER}", flush=True)


def skarpa_mun(img, x1, y1, x2, y2):
    g = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(cv2.resize(g, (192, 96)), cv2.CV_64F).var()


def prov():
    dev = "cuda"
    s, u = ladda()
    n = len(s)
    nval = max(32, n // 20)
    net = MunNet().to(dev).eval()
    net.load_state_dict(torch.load(VIKTER, map_location=dev))
    js = np.arange(n - nval, n)
    rader, mat = [], {"bikubisk": [], "nat": [], "facit": [], "psnr_b": [], "psnr_n": []}
    with torch.no_grad():
        for b in range(0, len(js), 16):
            j = js[b:b + 16]
            x = till_t(u[j], dev)
            p = ((net(x).clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            for k, jj in enumerate(j):
                bic = cv2.resize(np.asarray(u[jj]), (512, 512), interpolation=cv2.INTER_CUBIC)
                fac = np.asarray(s[jj])
                box = (100, 290, 412, 470)  # munnen i 512-rutan
                mat["bikubisk"].append(skarpa_mun(bic, *box))
                mat["nat"].append(skarpa_mun(p[k], *box))
                mat["facit"].append(skarpa_mun(fac, *box))
                mat["psnr_b"].append(cv2.PSNR(bic, fac))
                mat["psnr_n"].append(cv2.PSNR(p[k], fac))
                if len(rader) < 4 and jj % 7 == 0:
                    rader.append(np.hstack([bic, p[k], fac]))
    t = torch.randn(16, 3, 256, 256, device=dev, dtype=torch.half)
    neth = net.half()
    with torch.no_grad():
        for _ in range(5):
            neth(t)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            neth(t)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 20 * 1000
    f = np.mean(mat["facit"])
    print(f"munskärpa (Laplace) i % av facit: bikubisk {np.mean(mat['bikubisk']) / f * 100:.0f} %, "
          f"nätet {np.mean(mat['nat']) / f * 100:.0f} %")
    print(f"PSNR mot facit: bikubisk {np.mean(mat['psnr_b']):.2f} dB, nätet {np.mean(mat['psnr_n']):.2f} dB")
    print(f"fart: {ms:.1f} ms per 16 bilder (fp16)")
    if rader:
        cv2.imwrite(str(HERE / "private" / "mun_prov.jpg"), cv2.resize(np.vstack(rader), None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "train":
        steg = int(a[a.index("--steg") + 1]) if "--steg" in a else 20000
        train(steg)
    else:
        prov()
