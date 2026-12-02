"""Varför sluter han ögonen i strömmen (men inte offline)? Varianter på ett klipp: munöppning och ögonöppning.

  O  offline: hela klippet på en gång (G.inference), användaren = Robins egen bild, stilla
  OX offline, användaren = repots exempelperson (som i första provet)
  S  strömmat (servern), användaren = Robins bild
  SX strömmat, användaren = exempelpersonen
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import af_motor as am
import experiment_mun as em

HERE = Path(__file__).resolve().parent


def offline(m, x16):
    n = int(np.ceil(len(x16) / am.HOP))
    a = m.dp.wav2vec_preprocessor(x16, sampling_rate=16000, return_tensors="pt").input_values
    data = {"avatar_ref": None, "avatar_a": a, "user_a": torch.zeros_like(a), "user_frame": [m.still_frame] * n,
            "r_s": m.r_s}
    m.G.denoising_step_list = m.steg_tal
    lat = m.G.sample(data=data, a_cfg_scale=m.a_cfg, u_cfg_scale=m.u_cfg, nfe=m.nfe, use_kv_cache=True)
    f = []
    for i in range(0, n, am.BLOCK):
        blk = lat[:, i:i + am.BLOCK]
        if blk.shape[1] < am.BLOCK:
            blk = torch.cat([blk, blk[:, -1:].expand(1, am.BLOCK - blk.shape[1], -1)], 1)
        f += m.decode(blk)
    return f[:n]


def strom(m, x16):
    pcm = (resample_poly(x16, 3, 2) * 32767).clip(-32768, 32767).astype("<i2").tobytes()
    s = am.Session(m, 300)
    f = []
    for i in range(0, len(pcm), 9600):
        s.lagg_ljud(pcm[i:i + 9600])
        f += s.step(False)
    return f + s.step(True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    wav = HERE.parent / "private" / "eval" / "ljud" / (sys.argv[1] if sys.argv[1:] else "06_lang.wav")
    x, sr = sf.read(str(wav), dtype="float32")
    x16 = resample_poly(x if x.ndim == 1 else x.mean(1), 16000, sr).astype(np.float32)
    m = am.Motor(str(HERE / "private" / "robin_v4.jpg"))
    m.stabil = None
    robin = m.still_frame
    ex = cv2.cvtColor(cv2.imread(sorted((am.REPO / "data" / "user").glob("*.jpg"))[0]), cv2.COLOR_BGR2RGB)
    exempel = m._user_tensor(cv2.resize(ex, (512, 512)))
    rader = []
    for namn, user, fn in [("O", robin, offline), ("OX", exempel, offline), ("S", robin, strom), ("SX", exempel, strom)]:
        m.still_frame = user
        with torch.no_grad(), m._ac():
            m.still_row = m.G.encode_user_motion([user])
            m.still_motion = m.still_row.expand(1, am.BLOCK + 2, -1)
            f = fn(m, x16)
        p95, med, og, sluten = em.mun(f, ogon=True)
        print(f"{namn:3s}: mun p95 {p95:.3f} median {med:.3f} | ögon median {og:.4f}, slutna {sluten * 100:.0f} %", flush=True)
        idx = list(range(0, len(f), max(1, len(f) // 8)))[:8]
        rader.append(np.hstack([cv2.resize(f[i][47:815], (140, 140)) for i in idx]))
    cv2.imwrite(str(HERE / "private" / "ogon.jpg"), np.vstack(rader))


if __name__ == "__main__":
    main()
