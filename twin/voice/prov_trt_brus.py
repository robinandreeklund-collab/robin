"""Ett brussteg (VoxCPMLocDiT med cfg, 2 x 11 positioner) i TensorRT mot dagens kompilerade CUDA-graf.

  python prov_trt_brus.py fp32|bf16|fp16
Laddar bara brusstegens vikter ur VoxCPM2 (utan röst-LoRA: samma räkning, andra tal).
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vox_snabb as vx  # noqa: E402
from prov_trt import ledigt, snr, tid  # noqa: E402


def _sdpa(q, k, v, is_causal=False, enable_gqa=False, **_):
    """Uppmärksamheten utskriven: TensorRT-bygget delade annars modellen vid varje lager (enable_gqa stöds inte)."""
    assert not is_causal
    if k.shape[1] != q.shape[1]:
        n = q.shape[1] // k.shape[1]
        k, v = (a.unsqueeze(2).expand(-1, -1, n, -1, -1).reshape(q.shape[0], q.shape[1], a.shape[2], a.shape[3]) for a in (k, v))
    return torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, -1) @ v


class Steg(nn.Module):
    def __init__(self, est):
        super().__init__()
        self.est = est

    def forward(self, fast, x):
        """fast: [2, 7, c] (villkoren), x: [1, 4, 64] -> hastigheten med och utan villkor [2, 4, 64]."""
        e = self.est
        h, _ = e.decoder(torch.cat([fast, e.in_proj(x).expand(2, -1, -1)], 1), is_causal=False)
        return e.out_proj(h[:, 7:])


@torch.no_grad()
def main():
    from safetensors import safe_open
    from voxcpm.model.voxcpm2 import VoxCPMConfig
    from voxcpm.modules.locdit import VoxCPMLocDiTV2
    torch.cuda.set_per_process_memory_fraction(0.08)
    prec = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[sys.argv[1]]
    mapp = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots/*/"))[0]
    k = VoxCPMConfig.model_validate(json.load(open(mapp + "config.json", encoding="utf-8")))
    c = k.lm_config.model_copy(deep=True)
    d = k.dit_config
    c.hidden_size, c.intermediate_size, c.num_attention_heads = d.hidden_dim, d.ffn_dim, d.num_heads
    c.num_hidden_layers, c.kv_channels, c.vocab_size = d.num_layers, d.kv_channels, 0
    with safe_open(mapp + "model.safetensors", "pt") as f:
        pre = "feat_decoder.estimator."
        sd = {n[len(pre):]: f.get_tensor(n) for n in f.keys() if n.startswith(pre)}
    est = VoxCPMLocDiTV2(c, in_channels=k.feat_dim)
    est.load_state_dict(sd)
    r = est.decoder.rope_emb
    r.cos_cached, r.sin_cached = r.cos_cached[:64].clone(), r.sin_cached[:64].clone()
    s = Steg(est.float().cuda().eval()).requires_grad_(False)
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(1, 4, k.feat_dim, device="cuda", generator=g)
    t = est.time_mlp(est.time_embeddings(torch.tensor([0.7], device="cuda")))
    villkor = est.cond_proj(torch.randn(1, 4, k.feat_dim, device="cuda", generator=g))
    mu = torch.randn(1, 2, c.hidden_size, device="cuda", generator=g) * villkor.std()
    fast = torch.cat([torch.cat([mu, torch.zeros_like(mu)]), t.expand(2, 1, -1), villkor.expand(2, -1, -1)], 1)
    ref = s(fast, x).cpu().numpy()

    import torch_tensorrt as tt
    a, t0 = ledigt(), time.time()
    sdpa, nn.functional.scaled_dot_product_attention = nn.functional.scaled_dot_product_attention, _sdpa
    print("utskriven uppmärksamhet, SNR", snr(ref, s(fast, x).cpu().numpy()), "dB", flush=True)
    trt = tt.compile(s, ir="dynamo", inputs=[fast, x], enabled_precisions={prec}, use_explicit_typing=False,
                     min_block_size=1, optimization_level=5, truncate_double=True, workspace_size=1 << 30)
    nn.functional.scaled_dot_product_attention = sdpa
    print(f"TensorRT {sys.argv[1]} byggd på {time.time() - t0:.0f} s", [n for n, _ in trt.named_children()], flush=True)
    print("  SNR mot fp32", snr(ref, trt(fast, x).float().cpu().numpy()), "dB", flush=True)
    res = tid(lambda: [trt(fast, x) for _ in range(5)])
    print("  fem steg", res, f"minne {a - ledigt():.0f} MB", flush=True)

    s = s.to(torch.bfloat16)
    r.cos_cached, r.sin_cached = r.cos_cached.float(), r.sin_cached.float()
    fb, xb, ut = fast.bfloat16(), x.bfloat16(), torch.zeros(5, *ref.shape, device="cuda")

    def fem():
        for i in range(5):
            ut[i].copy_(s(fb, xb + i * 1e-3))
    gr = vx._Graf(fem, torch.cuda.graph_pool_handle(), True)
    print("i dag (bf16, kompilerad graf), fem steg", tid(gr), "SNR", snr(ref, ut[0].cpu().numpy()), "dB", flush=True)
    print("  TensorRT igen", tid(lambda: [trt(fast, x) for _ in range(5)]), flush=True)


if __name__ == "__main__":
    main()
