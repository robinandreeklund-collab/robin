"""Tränar munförbättraren: Real-ESRGAN (samma nät som sr.py, samma fart) finjusterat på Robins riktiga mun.

Data: munforb_data.py (modellens munruta 112x180 -> samma mun ur den riktiga 4K-bilden i 448x720, lagd över med
läpparnas landmärken). Facit per bild:

  låga frekvenser (det 512-bilden redan visar)  = lärarens (Real-ESRGAN som den är), så att färg och form inte flyttas
  detaljer (finare än 512-bilden)               = den riktiga bildens där den stämmer med modellens bild (läppar, hud,
                                                  skäggstubb, tänder som ser likadana ut), lärarens där den inte gör det
                                                  (t.ex. när modellen ritat tänderna annorlunda)

Ett talavsnitt (VAL) hålls utanför. Skriver private/munforb/mun_x4.pth (samma format som Real-ESRGAN-filen).

  twin/gpu/.venv/Scripts/python.exe twin/avatarforcing/munforb_trana.py [--steg 4000]
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sr  # noqa: E402

UT = HERE / "private" / "munforb"
VAL = ("prata_fritt", "video2_3")
MAX_FEL = 2.5   # landmärkenas restfel (px i 512-bilden): sämre överlägg än så används inte
TOL = 0.05      # hur mycket den riktiga bilden får skilja från modellens (låga frekvenser, 0..1) innan lärarens detaljer gäller


def lag(x, hw):
    """Låga frekvenser: det som finns kvar i 512-bildens upplösning."""
    return F.interpolate(F.interpolate(x, size=hw, mode="area"), size=x.shape[-2:], mode="bicubic", align_corners=False)


def facit(lr, hr, larare):
    """lr (N,3,h,w), hr (N,3,4h,4w) i 0..1 (RGB) -> (facit, mask)."""
    hw = lr.shape[-2:]
    with torch.no_grad():
        t = larare(lr).clamp(0, 1)
        lt = lag(t, hw)
        lh = lag(hr, hw)
        # den riktiga bildens färg och ljus -> modellens (per bild och kanal), annars lär sig nätet videons belysning
        mh, sh = lh.mean((2, 3), keepdim=True), lh.std((2, 3), keepdim=True) + 1e-4
        mt, st = lt.mean((2, 3), keepdim=True), lt.std((2, 3), keepdim=True) + 1e-4
        k = st / sh
        hr2 = (hr - mh) * k + mt
        lh2 = (lh - mh) * k + mt
        d = F.avg_pool2d((lh2 - lt).abs().mean(1, keepdim=True), 9, 1, 4)
        m = F.avg_pool2d(torch.exp(-(d / TOL) ** 2), 9, 1, 4)
        y = lt + m * (hr2 - lh2) + (1 - m) * (t - lt)
    facit.riktig = hr2.clamp(0, 1)  # den riktiga bilden i modellens färger (diskriminatorns "äkta" bilder)
    return y.clamp(0, 1), m, t


class Disk(torch.nn.Module):
    """Diskriminator (rutvis, spektralnormerad): skiljer riktiga munbilder från uppskalade. Den lär uppskalaren att
    rita trovärdig struktur; L1 och perceptuell förlust gav bara ett medelvärde (skärpa 2,2 mot den riktigas 10,1)."""

    def __init__(self):
        super().__init__()
        sn = torch.nn.utils.spectral_norm
        k = [3, 64, 128, 256, 512]
        lager = []
        for i in range(4):
            lager += [sn(torch.nn.Conv2d(k[i], k[i + 1], 4, 2, 1)), torch.nn.LeakyReLU(0.2, True)]
        lager += [sn(torch.nn.Conv2d(512, 1, 3, 1, 1))]
        self.n = torch.nn.Sequential(*lager)

    def forward(self, x):
        return self.n(x)


def sobel(x):
    g = x.mean(1, keepdim=True)
    return torch.cat([g[..., :, 1:] - g[..., :, :-1]], 1), g[..., 1:, :] - g[..., :-1, :]


def forlust(ut, y):
    ax, ay = sobel(ut)
    bx, by = sobel(y)
    return F.l1_loss(ut, y) + F.l1_loss(ax, bx) + F.l1_loss(ay, by)


class Perc(torch.nn.Module):
    """Perceptuell förlust (VGG19, tre nivåer): belönar rätt sorts struktur (porer, stubb, läpparnas veck) i stället
    för rätt pixel. Med bara L1 blev detaljerna ett medelvärde: 2,5 % närmare den riktiga bilden än läraren."""

    def __init__(self):
        super().__init__()
        import torchvision
        v = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        self.delar = torch.nn.ModuleList([v[:4], v[4:9], v[9:18]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        a, b = (a - self.m) / self.s, (b - self.m) / self.s
        f = 0.0
        for d in self.delar:
            a, b = d(a), d(b)
            f = f + F.l1_loss(a, b)
        return f


def skarpa(x):
    """Laplace-varians (som mat.py): hur mycket fin struktur bilden har."""
    g = x.mean(1, keepdim=True)
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    return float(F.conv2d(g, k).var((1, 2, 3)).mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steg", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--perc", type=float, default=0.0, help="vikt för den perceptuella förlusten (0 = bara L1)")
    ap.add_argument("--ut", default="mun_x4.pth")
    ap.add_argument("--gan", type=float, default=0.0, help="vikt för diskriminatorn (0 = ingen)")
    a = ap.parse_args()
    tr, va = [], []
    for f in sorted(glob.glob(str(UT / "data_*.npz"))):
        d = np.load(f)
        ok = d["fel"] < MAX_FEL
        namn = Path(f).stem[5:]
        (va if namn.startswith(VAL) else tr).append((d["lr"][ok], d["hr"][ok]))
        print(f"{namn}: {int(ok.sum())} av {len(ok)} par", flush=True)

    def ihop(lst):
        lr = torch.from_numpy(np.concatenate([x for x, _ in lst])[..., ::-1].copy()).permute(0, 3, 1, 2)
        hr = torch.from_numpy(np.concatenate([y for _, y in lst])[..., ::-1].copy()).permute(0, 3, 1, 2)
        return lr, hr  # uint8 på processorn (RGB)
    lr_t, hr_t = ihop(tr)
    lr_v, hr_v = ihop(va)
    print(f"träning {len(lr_t)} par, kontroll {len(lr_v)} par", flush=True)

    larare = sr.SRVGGNetCompact()
    larare.load_state_dict(torch.load(sr.VIKTER, map_location="cpu", weights_only=True)["params"])
    larare = larare.cuda().eval()
    elev = sr.SRVGGNetCompact()
    elev.load_state_dict(larare.state_dict())
    elev = elev.cuda().train()
    perc = Perc().cuda() if a.perc > 0 else None
    opt = torch.optim.Adam(elev.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steg, eta_min=a.lr / 10)
    disk = Disk().cuda() if a.gan > 0 else None
    opt_d = torch.optim.Adam(disk.parameters(), lr=a.lr, betas=(0.5, 0.99)) if disk is not None else None

    def gpu(x):
        return x.cuda().float() / 255

    @torch.no_grad()
    def kontroll():
        elev.eval()
        s = {"elev": 0.0, "larare": 0.0, "elev_riktig": 0.0, "larare_riktig": 0.0, "mask": 0.0,
             "skarpa_elev": 0.0, "skarpa_larare": 0.0, "skarpa_riktig": 0.0, "perc_elev": 0.0, "perc_larare": 0.0}
        n = 0
        for i in range(0, len(lr_v), 16):
            lr, hr = gpu(lr_v[i:i + 16]), gpu(hr_v[i:i + 16])
            y, m, t = facit(lr, hr, larare)
            u = elev(lr).clamp(0, 1)
            hw = lr.shape[-2:]
            det_y = y - lag(y, hw)
            s["elev"] += float(forlust(u, y)) * len(lr)
            s["larare"] += float(forlust(t, y)) * len(lr)
            # detaljerna mot den riktiga bildens, där den gäller (masken)
            s["elev_riktig"] += float((m * (u - lag(u, hw) - det_y).abs()).sum() / m.sum().clamp(min=1) / 3) * len(lr)
            s["larare_riktig"] += float((m * (t - lag(t, hw) - det_y).abs()).sum() / m.sum().clamp(min=1) / 3) * len(lr)
            s["mask"] += float(m.mean()) * len(lr)
            s["skarpa_elev"] += skarpa(u) * len(lr)
            s["skarpa_larare"] += skarpa(t) * len(lr)
            s["skarpa_riktig"] += skarpa(hr) * len(lr)
            if perc is not None:
                s["perc_elev"] += float(perc(u, y)) * len(lr)
                s["perc_larare"] += float(perc(t, y)) * len(lr)
            n += len(lr)
        elev.train()
        return {k: v / max(1, n) for k, v in s.items()}

    k0 = kontroll()
    k0["steg"] = 0
    print(f"före: {k0}", flush=True)
    matt = (lambda k: k["perc_elev"]) if perc is not None else (lambda k: k["elev"])
    if disk is not None:  # med diskriminator sparas det sista: skärpan är målet, och facit-förlusten stiger med flit
        matt = lambda k: -k["steg"]
    bast, t0 = matt(k0), time.time()
    rng = np.random.default_rng(0)
    for steg in range(1, a.steg + 1):
        ix = torch.from_numpy(rng.integers(0, len(lr_t), a.bs))
        lr, hr = gpu(lr_t[ix]), gpu(hr_t[ix])
        y, _, _ = facit(lr, hr, larare)
        g = float(rng.uniform(0.9, 1.1))  # lite olika ljus: samma på indata och facit
        lr, y = (lr * g).clamp(0, 1), (y * g).clamp(0, 1)
        riktig = (facit.riktig * g).clamp(0, 1)
        u = elev(lr)
        loss = forlust(u, y) + (a.perc * perc(u, y) if perc is not None else 0.0)
        if disk is not None:
            # diskriminatorn: riktiga munbilder mot uppskalade (gångjärnsförlust), sedan uppskalaren mot diskriminatorn
            ld = F.relu(1 - disk(riktig)).mean() + F.relu(1 + disk(u.detach())).mean()
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            opt_d.step()
            if steg > 300:  # diskriminatorn får ett försprång
                loss = loss - a.gan * disk(u).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if steg % 500 == 0 or steg == a.steg:
            k = kontroll()
            k["steg"] = steg
            ny = matt(k) < bast
            if ny:
                bast = matt(k)
                torch.save({"params": elev.state_dict(), "steg": steg, "kontroll": k, "fore": k0}, UT / a.ut)
            print(f"steg {steg}: kontroll {k['elev']:.5f} (läraren {k['larare']:.5f}), riktiga detaljer "
                  f"{k['elev_riktig']:.5f} (läraren {k['larare_riktig']:.5f}), perceptuellt {k['perc_elev']:.4f} "
                  f"(läraren {k['perc_larare']:.4f}), skärpa {1e4 * k['skarpa_elev']:.2f} (läraren "
                  f"{1e4 * k['skarpa_larare']:.2f}, riktig {1e4 * k['skarpa_riktig']:.2f}){' (bästa)' if ny else ''}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    print("klart", flush=True)


if __name__ == "__main__":
    main()
