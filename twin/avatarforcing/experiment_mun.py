"""Varför rör sig munnen nästan inte i strömmen (21 % av originalet) när samma modell offline ger 126 %?
Varianter på ett klipp, munöppningen mätt med MediaPipe (inre läppar / ansiktshöjd, 95:e percentilen):

  A  strömmat som i servern (fönster, KV från tomgången), fp32
  B  som A men ljudvillkoret ur hela klippet (wav2vec över allt, som offline)
  C  som A men KV-cachen från noll i stället för tomgången
  D  som A men a_cfg 3
  E  som A i bf16
"""
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import soundfile as sf
import torch
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.signal import resample_poly

import af_motor as am

HERE = Path(__file__).resolve().parent
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")


def mun(frames, ogon=False):
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), running_mode=vision.RunningMode.VIDEO, num_faces=1))
    op, og = [], []
    for i, f in enumerate(frames):
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), i * 40)
        if r.face_landmarks:
            p = r.face_landmarks[0]
            h = abs(p[152].y - p[10].y)
            op.append(abs(p[14].y - p[13].y) / h)
            og.append((abs(p[145].y - p[159].y) + abs(p[374].y - p[386].y)) / 2 / h)
    op, og = np.array(op), np.array(og)
    if ogon:
        return np.percentile(op, 95), np.median(op), np.median(og), (og < 0.6 * np.median(og[:25])).mean()
    return np.percentile(op, 95), np.median(op)


def kor(m, x16, variant):
    G = m.G
    G.denoising_step_list = m.steg_tal
    n_tot = math.ceil(len(x16) / am.HOP)
    full = None
    if variant == "B":
        full = m._wa(x16, n_tot)
    if variant == "C":
        x = torch.zeros(1, am.CLIP, 512, device="cuda")
        m.init_cache(x)
    else:
        s = am.Session(m, 300)
        x = s.x
    pos, k, frames = am.CLIP, 0, []
    a_cfg0 = m.a_cfg
    if variant == "D":
        m.a_cfg = 3.0
    while k < n_tot:
        if variant == "B":
            idx = [min(max(0, j), n_tot - 1) for j in range(k - 2, k + am.BLOCK)]
            a = full[:, idx]
            cond = G.prepare_cfg_condition(a, m.tyst12, m.still_motion, m.r_s, seq_len=am.BLOCK, context_len=2)
        else:
            cond = m.villkor(m.fonster(x16, k, True), None, None)
        xn = m.denoise(x[:, -2:], cond, pos - 2)
        x = torch.cat([x, xn[:, -am.BLOCK:]], 1)[:, -am.CLIP:]
        frames += m.decode(xn[:, -am.BLOCK:])
        k += am.BLOCK
        pos += am.BLOCK
    m.a_cfg = a_cfg0
    return frames[:n_tot]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    wav = HERE.parent / "private" / "eval" / "ljud" / (sys.argv[1] if sys.argv[1:] else "06_lang.wav")
    x, sr = sf.read(str(wav), dtype="float32")
    x16 = resample_poly(x if x.ndim == 1 else x.mean(1), 16000, sr).astype(np.float32)
    m = am.Motor(str(HERE / "private" / "robin_v4.jpg"), halv=False)
    m.stabil = None  # utan stabilisering (den ändrar inte munnen, men renare mätning)
    for v in ["A", "B", "C", "D"]:
        with torch.no_grad(), m._ac():
            f = kor(m, x16, v)
        p95, med = mun(f)
        print(f"{v}: mun p95 {p95:.3f}, median {med:.3f}", flush=True)
        cv2.imwrite(str(HERE / "private" / f"mun_{v}.jpg"), np.hstack([cv2.resize(f[i][100:700, 100:668], (227, 240)) for i in range(20, len(f), max(1, len(f) // 6))][:6]))
    m.G.to(torch.bfloat16)
    m.G.motion_autoencoder.dec.direction.float()
    with torch.no_grad(), m._ac():
        f = kor(m, x16, "A")
    p95, med = mun(f)
    print(f"E (bf16): mun p95 {p95:.3f}, median {med:.3f}", flush=True)


if __name__ == "__main__":
    main()
