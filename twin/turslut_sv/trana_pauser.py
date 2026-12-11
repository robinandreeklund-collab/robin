"""Tränar om den svenska bedömaren på Robins riktiga pauser (pauser.py) i stället för på avklippta meningar.

1. Grunden: KB-Whisper tiny + syntetisk svenska + Pipecats data, utan något av Robins ljud.
2. Fem varv: grunden tränas vidare på fyra femtedelar av Robins repliker och bedömer den femte, så att varje replik bedöms av
   en modell som aldrig hört den. Det är siffrorna som räknas (p_ny.json, läses av mat_pauser.py).
3. Slutmodellen tränas på allt (smart-turn-sv2.onnx). Appen byter inte modell av sig själv.

Ljudet ligger i en fil på disken som alla arbetare delar (annars kopieras cirka 10 GB till var och en).

  twin/gpu/.venv/Scripts/python.exe twin/turslut_sv/trana_pauser.py [--epoker 3] [--varv 12]
"""
import argparse
import json
import math
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import trana as T

SR, N, UT = T.SR, T.N, T.DATA / "rent"
BANK = UT / "grund.i16"


def bank():
    """Syntetisk svenska och Pipecats prov i en enda int16-fil: rader = (start, längd, etikett, svans, del)."""
    ix = UT / "grund.json"
    if not ix.exists():
        sv_tr, sv_val = T.svenska()
        up_tr, up_test = T.upstream()
        rader, at = [], 0
        with open(BANK, "wb") as f:
            for d, l in (("tr_sv", sv_tr), ("val_sv", sv_val), ("tr_up", up_tr), ("val_up", up_test)):
                for r in l:
                    a = (np.clip(r["ljud"][-N:], -1, 1) * 32767).astype(np.int16)
                    f.write(a.tobytes())
                    rader.append((at, len(a), r["etikett"], int(r["svans"]), d))
                    at += len(a)
        ix.write_text(json.dumps(rader))
    return json.loads(ix.read_text())


class Grund(torch.utils.data.Dataset):
    def __init__(self, rader, aug):
        self.r, self.aug, self.m = rader, aug, None

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        if self.m is None:
            self.m = np.memmap(BANK, np.int16, "r")
        at, n, y, svans, _ = self.r[i]
        a = self.m[at: at + n].astype(np.float32) / 32768
        if self.aug:
            a = T.forstark(a, np.random.default_rng(), bool(svans))
        elif svans:
            a = np.concatenate([a, np.zeros(SR // 4, np.float32)])
        return torch.from_numpy(T.mel(a)), torch.tensor(float(y))


def brus(x, n, rng):
    """Rumsbrus ur klippets egna tystaste bitar: samma sorts tystnad efter slut och pauser, så att bara talet skiljer dem."""
    h = 320
    b = x[: len(x) // h * h].reshape(-1, h)
    e = (b ** 2).mean(1)
    b = b[np.argsort(e)[: max(4, len(e) // 12)]]
    f, ut = np.hanning(h + 1)[:h], np.zeros(n + 2 * h, np.float32)
    for i in range(0, n + h, h // 2):
        ut[i: i + h] += b[rng.integers(len(b))] * f
    return ut[h: h + n]


def klipp(x, tal, ms, rng, aug):
    x = x.astype(np.float32) / 32768
    s = tal + 60 * 16  # 60 ms efter talet är alltid riktigt ljud (utklang, andning)
    a = np.concatenate([x[:s], brus(x[:s], max(0, ms - 60) * 16, rng)])
    if aug:
        a = a * rng.uniform(0.3, 1.5)
        if rng.random() < 0.5:
            a = a + rng.standard_normal(len(a)).astype(np.float32) * np.sqrt((a ** 2).mean() + 1e-9) / 10 ** (rng.uniform(18, 45) / 20)
        if rng.random() < 0.3 and len(a) > 4 * SR:  # kortare sammanhang
            a = a[-int(rng.uniform(2.5, 8) * SR):]
    return a


class Pauser(torch.utils.data.Dataset):
    """Robins pauser. Träning: slumpad tystnad. Prov: en rad per (paus, ms)."""

    def __init__(self, rader, ljud, aug):
        self.aug, self.L = aug, ljud
        self.r = [(r, None) for r in rader] if aug else [(r, ms) for r in rader for ms, _, _ in r["rad"]]

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        r, ms = self.r[i]
        rng = np.random.default_rng(None if self.aug else r["nr"])
        ms = int(rng.uniform(64, 450)) if self.aug else ms
        return torch.from_numpy(T.mel(klipp(self.L[r["nr"]], r["tal_prov"], ms, rng, self.aug))), torch.tensor(float(r["slut"]))


def lar(model, dl, steg_tot, lr, namn, t0):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    varm = max(1, steg_tot // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / varm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steg_tot))))
    model.train()
    steg = 0
    while steg < steg_tot:
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x).float()
            pw = ((y == 0).sum() / (y == 1).sum().clamp(min=1)).clamp(0.1, 10)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            steg += 1
            if steg % 100 == 0:
                print(f"{namn} {steg}/{steg_tot} förlust {loss.item():.3f} {time.time() - t0:.0f} s", flush=True)
            if steg >= steg_tot:
                break


def svar(model, ds):
    model.eval()
    ut = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in torch.utils.data.DataLoader(ds, batch_size=64):
            ut.append(torch.sigmoid(model(x.cuda()).float()).cpu().numpy())
    return np.concatenate(ut)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoker", type=float, default=3)
    ap.add_argument("--varv", type=int, default=12, help="genomgångar av Robins pauser per varv")
    ap.add_argument("--etikett", default="ny")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    t0, b = time.time(), bank()
    tr = [r for r in b if r[4] == "tr_up"] + [r for r in b if r[4] == "tr_sv"] * 2
    model = T.bygg_modell().cuda()
    if not (UT / "grund.pt").exists():
        dl = torch.utils.data.DataLoader(Grund(tr, True), batch_size=48, shuffle=True, num_workers=4, persistent_workers=True, drop_last=True)
        lar(model, dl, int(len(dl) * a.epoker), 5e-5, "grund", t0)
        torch.save(model.state_dict(), UT / "grund.pt")
        for d in ("val_sv", "val_up"):
            v = [r for r in b if r[4] == d]
            print(d, T.matt(svar(model, Grund(v, False)), np.array([r[2] for r in v])), flush=True)
    grund = torch.load(UT / "grund.pt")
    R = json.loads((UT / "pauser.json").read_text(encoding="utf-8"))
    z = np.load(UT / "ljud.npz")
    L = {r["nr"]: z[f"n{r['nr']}"] for r in R}
    R = [r for r in R if len(L[r["nr"]]) >= r["tal_prov"] + 60 * 16]
    grupper = sorted({(r["typ"], r["grupp"]) for r in R})
    random.Random(1).shuffle(grupper)
    del_ = {}
    for typ in ("samtal", "berattar", "fritt"):
        for i, g in enumerate([g for g in grupper if g[0] == typ]):
            del_[g[1]] = i % 5
    p_ny, p_gr = {}, {}

    def finslipa(rader, namn):
        model.load_state_dict(grund)
        rob = Pauser(rader, L, True)
        slump = random.Random(2).sample(tr, min(len(tr), len(rob) * a.varv // 2))  # lite av grunden så att den inte glöms
        ds = torch.utils.data.ConcatDataset([rob] * a.varv + [Grund(slump, True)])
        dl = torch.utils.data.DataLoader(ds, batch_size=48, shuffle=True, num_workers=0, drop_last=True)
        lar(model, dl, len(dl), 3e-5, namn, t0)

    for k in range(5):
        prov = [r for r in R if del_[r["grupp"]] == k]
        ds = Pauser(prov, L, False)
        for mal, gor in ((p_gr, lambda: model.load_state_dict(grund)), (p_ny, lambda: finslipa([r for r in R if del_[r["grupp"]] != k], f"varv {k}"))):
            gor()
            for (r, ms), p in zip(ds.r, svar(model, ds)):
                mal.setdefault(r["nr"], []).append(round(float(p), 4))
    (UT / "p_grund.json").write_text(json.dumps(p_gr))
    (UT / f"p_{a.etikett}.json").write_text(json.dumps(p_ny))
    finslipa(R, "slut")
    torch.save(model.state_dict(), UT / f"{a.etikett}.pt")
    print(f"KLART {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
