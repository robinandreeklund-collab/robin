"""Del 3 i utvecklingsplanen, steg 1: skiljer sig ljudvillkoret i strömmen (glidande wav2vec-fönster per block, som
af_motor.fonster/villkor) från villkoret ur hela klippet (som offline)? Bara ljudkodaren, på processorn: rör varken
grafikkortet eller den levande tvillingen.

Per variant: cos per bild mot hela klippet (medel, 10:e percentilen) och hur stor villkorsvektorn är
(L2-norm relativt hela klippet: < 1 = svagare villkor = mindre mun?).

  twin/avatarforcing/.venv/Scripts/python.exe twin/avatarforcing/diag_w2v.py [klipp=minne]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

AF = Path("C:/Users/robin/Documents/robin/twin/avatarforcing")
REPO = AF / "AvatarForcing"
UT = AF.parent / "private" / "baslinje" / "diag_w2v"
SR, HOP, BLOCK = 16000, 640, 10
KLIPP = {"minne": ("fritt_sv_minne_01", 5, 45), "mbp": ("mbp_ord_01", 0, 30), "en": ("fritt_en_01", 5, 35)}


def ljud(namn):
    tag, a, b = KLIPP[namn]
    slate, nr = tag.rsplit("_", 1)
    mov = AF.parent / "private" / "livelinkface" / "2026-12-07" / tag / f"{slate}_{int(nr)}_iPhone.mov"
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-to", str(b), "-i", str(mov), "-vn", "-ac", "1",
                        "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def kodare():
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    from omegaconf import OmegaConf
    from models.avatarforcing.AvatarForcing import AudioEncoder
    opt = OmegaConf.load("configs/inference.yaml")
    enc = AudioEncoder(opt)
    sd = torch.load("pretrained_dir/flow_transformer.pth", map_location="cpu", weights_only=True)
    sd = {k[len("audio_encoder."):]: v for k, v in sd.items() if k.startswith("audio_encoder.")}
    fel = enc.load_state_dict(sd, strict=False)
    print("ljudkodaren laddad,", len(sd), "vikter; saknas:", [k for k in fel.missing_keys if "wav2vec2" not in k][:5])
    return enc.eval()


def koda(enc, a, n, norm=None):
    if norm is None:
        x = (a - a.mean()) / np.sqrt(a.var() + 1e-7)
    else:
        x = (a - norm[0]) / norm[1]
    t = torch.from_numpy(x.astype(np.float32))[None]
    need = n * HOP
    t = t[:, :need] if t.shape[1] >= need else torch.nn.functional.pad(t, (0, need - t.shape[1]))
    with torch.no_grad():
        return enc.inference(t, seq_len=n)[0].numpy()


def glidande(enc, a, ctx, la, norm_s=10.0, skift=2):
    """Som af_motor: för blocket på bild k, fönstret (k-2-ctx-skift .. k+10+la-skift), raderna ctx..ctx+12,
    de 10 nya (k..k+9) sparas. Rad för bild f motsvarar ljudbild f-skift."""
    n_f = len(a) // HOP
    n = ctx + BLOCK + 2 + la
    ut = np.zeros((n_f + BLOCK, 512), np.float32)
    for k in range(0, n_f, BLOCK):
        s, e = (k - 2 - ctx - skift) * HOP, (k + BLOCK + la - skift) * HOP
        seg = a[max(0, s):min(e, len(a))]
        seg = np.concatenate([np.zeros(max(0, -s), np.float32), seg, np.zeros(max(0, e - len(a)), np.float32)])
        norm = None
        if norm_s > 0:
            bit = a[max(0, min(e, len(a)) - int(norm_s * SR)):min(e, len(a))]
            norm = (float(bit.mean()), float(np.sqrt(bit.var() + 1e-7)))
        f = koda(enc, seg, n, norm)[ctx:ctx + BLOCK + 2]
        ut[k:k + BLOCK] = f[2:]
    return ut[:n_f]


def jamfor(ref, x, skift=2):
    r, y = ref[:len(ref) - skift], x[skift:len(ref)]  # rad f i strömmen = ljudbild f-skift
    n = min(len(r), len(y))
    r, y = r[:n], y[:n]
    cos = (r * y).sum(1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(y, axis=1) + 1e-9)
    # hur mycket villkoret "rör sig" (skillnad bild till bild): munnens drivkraft
    dr, dy = np.linalg.norm(np.diff(r, axis=0), axis=1), np.linalg.norm(np.diff(y, axis=0), axis=1)
    return {"cos_medel": round(float(cos.mean()), 4), "cos_p10": round(float(np.percentile(cos, 10)), 4),
            "norm_rel": round(float(np.linalg.norm(y, axis=1).mean() / np.linalg.norm(r, axis=1).mean()), 4),
            "rorelse_rel": round(float(dy.mean() / dr.mean()), 4),
            "rorelse_r": round(float(np.corrcoef(dr, dy)[0, 1]), 4)}


def main():
    namn = sys.argv[1] if sys.argv[1:] else "minne"
    torch.set_num_threads(16)
    UT.mkdir(parents=True, exist_ok=True)
    enc = kodare()
    a = ljud(namn)
    n_f = len(a) // HOP
    hel = koda(enc, a[:n_f * HOP], n_f)
    np.save(UT / f"{namn}_hel.npy", hel)

    res = {}
    for v, (ctx, la, ns) in {"strom_idag": (38, 5, 10.0), "strom_utan_norm": (38, 5, 0.0),
                             "ctx100_la5": (100, 5, 10.0), "ctx38_la15": (38, 15, 10.0),
                             "ctx38_la2": (38, 2, 10.0), "ctx100_la25": (100, 25, 10.0)}.items():
        x = glidande(enc, a, ctx, la, ns)
        np.save(UT / f"{namn}_{v}.npy", x)
        res[v] = jamfor(hel, x)
        print(v, res[v], flush=True)
    (UT / f"{namn}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
