"""Röst-LoRA tränad som rösten används: varje yttrande fortsätter direkt efter Robins referensklipp.

trana.py tränar på lösa yttranden ([text][ljud]). I drift ser modellen i stället
  [humörklippet] [klippets text + ny text] [klippets ljud med slutpaus] -> nytt ljud
och det är i den övergången första ordet försvinner (2026-12-10). Här byggs varje prov så, förlusten räknas bara på det nya
ljudet. Tystnaden före talet varieras (60-500 ms): med 40-100 ms lärde sig modellen att tystnad alltid är slutet, och när den
själv började med en tyst ljudbit avbröt den hela meningen (40 % av klippen, 2026-12-10).

Valideringen är "Berätta ett minne" (voice_lora_llf/allt/val.jsonl), som inte tränas. Förlusten säger lite om tappade
ord, så flera lägen sparas (ut/steg_<n>/) och jämförs med twin/eval/prov_uttal.py.

Grafikkortet behövs. Data och vikter är Robins röst och stannar i twin/private/ (gitignorerat).

  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/trana_prompt.py --ut <mapp> [--fran <lora>] [--steg 600]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_server_vox as vs  # noqa: E402

PRIVAT = Path(__file__).resolve().parents[2] / "private"
SR = 16000


def las_jsonl(p):
    return [json.loads(r) for r in open(p, encoding="utf-8") if r.strip()]


def klipp(w: np.ndarray, fore: float, efter: float = 0.16) -> np.ndarray:
    """Talet med bestämd tystnad före och efter. Gränsen följer inspelningens eget brus (telefonens ligger högt)."""
    h = SR // 100
    e = np.sqrt((w[:len(w) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12)
    tal = np.flatnonzero(e > max(0.004, 2.0 * np.percentile(e, 5), 0.04 * np.percentile(e, 95)))
    if not len(tal):
        return w
    a, b = tal[0] * h - int(fore * SR), (tal[-1] + 1) * h + int(efter * SR)
    w = np.pad(w, (max(0, -a), max(0, b - len(w))))
    a, b = a + max(0, -a), b + max(0, -a)
    return w[a:b]


def satt_ihop(ref, ids, prompt_ny, n_prompt, P, D):
    """En rad som i drift: [103 ref 104][text 101][promptljud + nytt ljud]. Förlusten bara på det nya ljudet."""
    R, T, A = len(ref), len(ids), len(prompt_ny)
    noll = torch.zeros(1, P, D)
    tok = torch.tensor([103] + [0] * R + [104] + ids + [101] + [0] * A)
    feat = torch.cat([noll, ref, noll, torch.zeros(T + 1, P, D), prompt_ny])
    tm = torch.tensor([1] + [0] * R + [1] * (T + 2) + [0] * A)
    lm = torch.zeros(len(tok))
    lm[len(tok) - A + n_prompt:] = 1
    lab = torch.zeros(len(tok), dtype=torch.long)
    lab[-1] = 1
    return tok, feat, tm, 1 - tm, lm, lab


def packa(rader):
    n = max(len(r[0]) for r in rader)
    return [torch.stack([torch.cat([r[i], r[i].new_zeros((n - len(r[i]),) + r[i].shape[1:])]) for r in rader]).cuda()
            for i in range(6)]


def ladda_modell(r, alpha, fran=None, lm=True, dit=True):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model
    cfg = LoRAConfig(enable_lm=lm, enable_dit=dit, enable_proj=False, r=r, alpha=alpha, dropout=0.0)
    m = VoxCPM2Model.from_local(snapshot_download("openbmb/VoxCPM2", local_files_only=True), optimize=False, training=True,
                                device="cuda", lora_config=cfg)
    for n, p in m.named_parameters():
        if not p.requires_grad and "audio_vae" not in n:
            p.data = p.data.to(torch.bfloat16)
    m = m.to("cuda")
    if fran:
        sd, namn = load_file(str(Path(fran) / "lora_weights.safetensors")), dict(m.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                namn[k].copy_(v)
        print(f"fortsätter från {fran} ({len(sd)} tensorer)", flush=True)
    bara_nytt(m.feat_decoder)
    m.train()
    m.audio_vae.eval()
    return m, cfg


def bara_nytt(dec):
    """Diffusionsdelen räknas bara för ljudbitarna som har förlust. Annars gick minnet (30 GB) till referensklippet."""
    orig = dec.compute_loss

    def compute_loss(x1, mu, cond=None, tgt_mask=None, progress=0.0):
        i = tgt_mask.flatten(1).amax(1).nonzero()[:, 0]
        return orig(x1[i], mu[i], cond=cond[i], tgt_mask=tgt_mask[i], progress=progress)
    dec.compute_loss = compute_loss


def spara(m, cfg, ut: Path):
    from safetensors.torch import save_file
    ut.mkdir(parents=True, exist_ok=True)
    save_file({n: p.detach().cpu().contiguous() for n, p in m.named_parameters() if "lora_" in n},
              str(ut / "lora_weights.safetensors"))
    (ut / "lora_config.json").write_text(cfg.model_dump_json(), encoding="utf-8")


@torch.no_grad()
def bygg(m, rader, forskjut=(0.06, 0.15, 0.30, 0.50)):
    """Alla yttranden kodade efter prompten, en gång per starttystnad. -> lista av [variant] -> (ids, feat, n_prompt)"""
    vae, P = m.audio_vae, m.patch_size
    bit = P * m.chunk_size
    prompt = librosa.load(vs.prompt_ref(), sr=SR, mono=True)[0]
    prompt = np.pad(prompt, (-len(prompt) % bit, 0))

    def koda(w):
        w = np.pad(w, (0, -len(w) % bit))
        z = vae.encode(torch.from_numpy(w)[None].cuda(), SR).cpu()
        return z.view(vae.latent_dim, -1, P).permute(1, 2, 0).float()
    ut = []
    for r in rader:
        w = librosa.load(r["audio"], sr=SR, mono=True)[0]
        ids = list(m.text_tokenizer(vs.REF_TEXT + r["text"]))
        ut.append([(ids, koda(np.concatenate([prompt, klipp(w, f)])), len(prompt) // bit) for f in forskjut])
    refs = {h: koda(librosa.load(vs.ref_for(h), sr=SR, mono=True)[0]) for h in ("neutral", "glad", "bestamd", "berattande")}
    return ut, refs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PRIVAT / "voice_lora_llf" / "allt"))
    ap.add_argument("--ut", required=True)
    ap.add_argument("--fran", default="", help="fortsätt från den här LoRA:n (annars från basmodellen)")
    ap.add_argument("--steg", type=int, default=600)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--del", dest="del_", type=int, default=2, help="så många åt gången på kortet")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--stopp", type=float, default=0.2, help="vikt för stopp-förlusten")
    ap.add_argument("--spara-var", type=int, default=150)
    a = ap.parse_args()
    ut = Path(a.ut)
    m, cfg = ladda_modell(a.r, a.r, a.fran)
    t = time.time()
    train, refs = bygg(m, las_jsonl(Path(a.data) / "train.jsonl"))
    val, _ = bygg(m, las_jsonl(Path(a.data) / "val.jsonl"), (0.06,))
    P, D = m.patch_size, m.audio_vae.latent_dim
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"{len(train)} yttranden, {len(val)} till validering, kodade på {time.time() - t:.0f} s", flush=True)

    def forlust(prover):
        tok, feat, tm, am, lm, lab = packa([satt_ihop(ref, *p, P, D) for p, ref in prover])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(tok, tm, feat, am, lm, None, lab)
        return o["loss/diff"].float(), o["loss/stop"].float()

    @torch.no_grad()
    def validera():
        m.eval()
        lage = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.manual_seed(0)
        d = [[x.item() for x in forlust([(v[0], refs["neutral"]) for v in val[i:i + a.del_]])]
             for _ in range(4) for i in range(0, len(val), a.del_)]
        torch.set_rng_state(lage[0])
        torch.cuda.set_rng_state(lage[1])
        m.train()
        return [round(float(x), 4) for x in np.mean(d, 0)]
    tranbara = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tranbara, lr=a.lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / a.steg)))))
    logg = [{"steg": 0, "val": validera()}]
    print("steg 0: validering (ljud, stopp)", logg[0]["val"], flush=True)
    random.seed(0)
    t = time.time()
    for steg in range(1, a.steg + 1):
        # hälften neutral: så används rösten oftast
        prover = [(random.choice(p), refs["neutral" if random.random() < 0.5 else random.choice(list(refs))])
                  for p in random.sample(train, a.batch)]
        opt.zero_grad(set_to_none=True)
        d = s = 0.0
        for i in range(0, a.batch, a.del_):
            x, y = forlust(prover[i:i + a.del_])
            ((x + a.stopp * y) * a.del_ / a.batch).backward()
            d, s = d + x.item() * a.del_ / a.batch, s + y.item() * a.del_ / a.batch
        torch.nn.utils.clip_grad_norm_(tranbara, 1.0)
        opt.step()
        plan.step()
        if steg % 50 == 0:
            logg.append({"steg": steg, "val": validera(), "train": [round(d, 4), round(s, 4)]})
            print(f"steg {steg}: validering {logg[-1]['val']}, träning {logg[-1]['train']}, {time.time() - t:.0f} s, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if steg % a.spara_var == 0:
            spara(m, cfg, ut / f"steg_{steg}")
    (ut / "logg.json").write_text(json.dumps(logg, indent=1), encoding="utf-8")
    print("KLART", flush=True)


if __name__ == "__main__":
    main()
