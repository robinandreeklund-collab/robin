"""Finjusterar Avatar Forcing på Robins egen rörelsestil (LoRA på rörelsetransformern; originalvikterna orörda).

Samma träning som modellen: flow matching (x_t = (1-s) x0 + s brus, målet v = brus - x0), klipp om 50 bilder i block
om 10 med en egen brusnivå per block (diffusion forcing) och blockvis orsaksmask, och villkoren släpps ibland (10 %)
så att CFG fungerar. Villkoret är Robins ljud; användaren tyst och stilla (som när tvillingen pratar). Data:
private/trana/data.npz (trana_data.py). Ett talavsnitt hålls utanför och används för att se att det inte bara
memorerar. Skriver private/trana/lora.pt (bästa) och logg.

  .venv\\Scripts\\python.exe trana.py [steg=2000] [r=16]
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
REPO = HERE / "AvatarForcing"
sys.path.insert(0, str(REPO))
import lora  # noqa: E402

UT = HERE / "private" / "trana"
L, BLOCK = 50, 10
VAL = ("prata_fritt",)


def ladda_modell():
    cwd = os.getcwd()
    os.chdir(REPO)
    import inference as af
    opt = OmegaConf.merge(OmegaConf.load("configs/inference.yaml"), OmegaConf.create({
        "mae_ckpt_path": "pretrained_dir/motion_autoencoder.pth", "ckpt_path": "pretrained_dir/flow_transformer.pth",
        "result_dir": str(UT), "rank": 0, "ngpus": 1}))
    af.opt = opt
    agent = af.InferenceAgent(opt)
    os.chdir(cwd)
    G = agent.G
    G.requires_grad_(False)
    return G


def fonster(seg, rng, n):
    out = []
    for _ in range(n):
        rd, wa = seg[rng.integers(len(seg))]
        i = rng.integers(0, len(rd) - L + 1)
        out.append((rd[i:i + L], wa[i:i + L]))
    x0 = torch.from_numpy(np.stack([o[0] for o in out])).float().cuda()
    wa = torch.from_numpy(np.stack([o[1] for o in out])).float().cuda()
    return x0, wa


def forlust(G, x0, wa, r_s, gen=None, t=None):
    B = x0.shape[0]
    if t is None:
        t = G._get_timestep(0, G.num_train_timestep, B, L, BLOCK).float()
    s = (t / G.num_train_timestep)[..., None]  # scheduler: shift 1, sigma = t / 1000
    brus = torch.randn(x0.shape, device="cuda", generator=gen)
    xt = (1 - s) * x0 + s * brus
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = G.flow_transformer(t, xt, wa.clone(), torch.zeros_like(wa), torch.zeros_like(wa),
                               r_s.expand(B, -1).clone(), train=gen is None)
    return F.mse_loss(v.float(), brus - x0)


@torch.no_grad()
def validera(G, val, r_s, n=64):
    rng = np.random.default_rng(0)
    gen = torch.Generator("cuda").manual_seed(0)
    x0, wa = fonster(val, rng, n)
    t = torch.from_numpy(rng.integers(0, 1000, (n, L // BLOCK)).repeat(BLOCK, 1)).float().cuda()
    return float(forlust(G, x0, wa, r_s, gen, t))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    steg = int(sys.argv[1]) if sys.argv[1:] else 2000
    r = int(sys.argv[2]) if sys.argv[2:] else 16
    d = np.load(UT / "data.npz")
    namn = sorted({k[:-3] for k in d.files if k.endswith("_rd")})
    seg = {k: (d[k + "_rd"].astype(np.float32), d[k + "_wa"].astype(np.float32)) for k in namn if len(d[k + "_rd"]) >= L}
    val = [v for k, v in seg.items() if k.startswith(VAL)]
    tr = [v for k, v in seg.items() if not k.startswith(VAL)]
    print(f"träning: {sum(len(v[0]) for v in tr)} bilder i {len(tr)} avsnitt, kontroll: {sum(len(v[0]) for v in val)} bilder",
          flush=True)
    G = ladda_modell()
    r_s = torch.from_numpy(d["r_s"]).float().cuda().reshape(1, -1)
    lora.SKALA[0] = 1.0
    params = lora.lagg_till(G.flow_transformer, r=r, alpha=r)
    print(f"LoRA r={r}: {sum(p.numel() for p in params) / 1e6:.1f} M parametrar", flush=True)
    G.flow_transformer.train()
    lora.SKALA[0] = 0.0
    bas = validera(G, val, r_s)
    lora.SKALA[0] = 1.0
    print(f"kontroll före: {bas:.4f}", flush=True)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100) * 0.5 * (1 + math.cos(math.pi * i / steg)))
    rng = np.random.default_rng(1)
    bast, t0, logg = bas, time.time(), []
    for i in range(steg):
        x0, wa = fonster(tr, rng, 32)
        loss = forlust(G, x0, wa, r_s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if (i + 1) % 100 == 0:
            G.flow_transformer.eval()
            v = validera(G, val, r_s)
            G.flow_transformer.train()
            logg.append((i + 1, float(loss), v))
            mark = ""
            if v < bast:
                bast = v
                torch.save({"r": r, "sd": lora.tillstand(G.flow_transformer), "steg": i + 1, "kontroll": v, "fore": bas},
                           UT / "lora.pt")
                mark = " (sparad)"
            print(f"steg {i + 1}: träning {float(loss):.4f}, kontroll {v:.4f} (före {bas:.4f}){mark}, "
                  f"{(time.time() - t0) / (i + 1):.2f} s/steg", flush=True)
    np.save(UT / "logg.npy", np.array(logg))
    print(f"klart: bästa kontroll {bast:.4f} mot {bas:.4f} före", flush=True)


if __name__ == "__main__":
    main()
