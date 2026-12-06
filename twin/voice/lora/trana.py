"""Tränar en LoRA för VoxCPM2 på Robins röst (research/stacken-under-huven-2026-12-06.md, steg 2).

Data från forbered.py (twin/private/voice_lora/train.jsonl och val.jsonl). LoRA på språkmodellerna (base_lm,
residual_lm) och diffusionsdelen (LocDiT), resten fryst. Bästa vikterna efter valideringsförlust sparas i
twin/private/voice_lora/lora/ (gitignorerat; vikter av Robins röst hör inte hemma i git).

Grafikkortet behövs helt: stoppa röst, ansikte och hjärna först (start_tvillingen.ps1 -Stoppa).

  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/trana.py [--steg 800] [--r 32]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import librosa
import torch

TWIN = Path(__file__).resolve().parents[2]
DATA = TWIN / "private" / "voice_lora"


def las_jsonl(p):
    return [json.loads(r) for r in open(p, encoding="utf-8") if r.strip()]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steg", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--val-var", type=int, default=50, help="validera var N:e steg")
    ap.add_argument("--ut", default=str(DATA / "lora"))
    a = ap.parse_args()

    from huggingface_hub import snapshot_download
    from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model
    from voxcpm.training.data import BatchProcessor, HFVoxCPMDataset

    path = snapshot_download("openbmb/VoxCPM2", local_files_only=True)
    cfg = LoRAConfig(enable_lm=True, enable_dit=True, enable_proj=False, r=a.r, alpha=a.alpha, dropout=0.0)
    model = VoxCPM2Model.from_local(path, optimize=False, training=True, device="cuda", lora_config=cfg)
    # träningsläget lämnar modellen på CPU: frysta basvikter i bf16 på kortet, LoRA-vikterna och ljudavkodaren i fp32
    for n, p_ in model.named_parameters():
        if not p_.requires_grad and "audio_vae" not in n:
            p_.data = p_.data.to(torch.bfloat16)
    model = model.to("cuda")
    model.train()
    model.audio_vae.eval()
    tranbara = [p for n, p in model.named_parameters() if p.requires_grad]
    print(f"tränbara parametrar: {sum(p.numel() for p in tranbara) / 1e6:.1f} M av "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} M", flush=True)
    proc = BatchProcessor(config=model.config, audio_vae=model.audio_vae, dataset_cnt=1, device=torch.device("cuda"))
    sr = model.audio_vae.sample_rate

    def prov(rad):
        w, _ = librosa.load(rad["audio"], sr=sr, mono=True)
        return {"text_ids": list(model.text_tokenizer(rad["text"])), "audio_array": w, "audio_sampling_rate": sr,
                "dataset_id": 0, "is_prompt": False}
    train = [prov(r) for r in las_jsonl(DATA / "train.jsonl")]
    val = [prov(r) for r in las_jsonl(DATA / "val.jsonl")]
    print(f"{len(train)} träningsprov, {len(val)} valideringsprov", flush=True)

    def forlust(prover):
        batch = HFVoxCPMDataset.collate_fn(prover)
        packed = proc(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(packed["text_tokens"], packed["text_mask"], packed["audio_feats"], packed["audio_mask"],
                        packed["loss_mask"], packed["position_ids"], packed["labels"])
        return out["loss/diff"].float() + out["loss/stop"].float(), out

    def validera():
        model.eval()
        tot = []
        with torch.no_grad():
            torch.manual_seed(0)  # samma brus varje gång: jämförbar förlust
            for i in range(0, len(val), a.batch):
                tot.append(forlust(val[i:i + a.batch])[0].item())
        model.train()
        return sum(tot) / len(tot)

    opt = torch.optim.AdamW(tranbara, lr=a.lr, weight_decay=0.01)
    varm = 50
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / varm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steg))))
    Path(a.ut).mkdir(parents=True, exist_ok=True)
    basta = validera()
    print(f"steg 0: valideringsförlust {basta:.4f} (utan LoRA)", flush=True)
    logg = [{"steg": 0, "val": basta}]
    random.seed(0)
    t0 = time.time()
    for steg in range(1, a.steg + 1):
        batch = random.sample(train, min(a.batch, len(train)))
        loss, out = forlust(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tranbara, 1.0)
        opt.step()
        sched.step()
        if steg % 10 == 0:
            print(f"steg {steg}: förlust {loss.item():.4f} (diff {out['loss/diff'].item():.4f}, stopp "
                  f"{out['loss/stop'].item():.4f}), {time.time() - t0:.0f} s", flush=True)
        if steg % a.val_var == 0 or steg == a.steg:
            v = validera()
            logg.append({"steg": steg, "val": v, "train": loss.item()})
            ny = v < basta
            if ny:
                basta = v
                from safetensors.torch import save_file
                save_file({k: t.contiguous() for k, t in model.get_lora_state_dict().items()},
                          str(Path(a.ut) / "lora_weights.safetensors"))
                (Path(a.ut) / "lora_config.json").write_text(cfg.model_dump_json(), encoding="utf-8")
            print(f"steg {steg}: valideringsförlust {v:.4f}{'  (bästa, sparad)' if ny else ''}", flush=True)
    (Path(a.ut) / "logg.json").write_text(json.dumps(logg, indent=1), encoding="utf-8")
    print(f"klart: bästa valideringsförlust {basta:.4f} (utan LoRA {logg[0]['val']:.4f})", flush=True)


if __name__ == "__main__":
    main()
