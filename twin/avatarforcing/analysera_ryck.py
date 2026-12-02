"""Var kommer rycken ifrån? Genererar tal (mätklippen i twin/private/eval/ljud) som servern gör, sparar rörelsen
(latenterna efter justera) och mäter rycket i rörelsen och i bildrutorna. Sedan avkodas samma rörelse igen med
ändringar (utan stabilisering, med utjämning) så att det syns vilken del som rycker.

  .venv\\Scripts\\python.exe analysera_ryck.py [klipp=06_lang] [varianter...]
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))
import af_motor as am  # noqa: E402
import skakning  # noqa: E402

EVAL = HERE.parent / "private" / "eval"
UT = HERE / "private" / "ryck"


def ryck(c):
    a = np.linalg.norm(np.diff(c, 2, axis=0), axis=1)
    a = a[~np.isnan(a)]
    return a.mean(), np.percentile(a, 95)


def video(frames, path):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25",
                          "-i", "pipe:0", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def pix(path):
    fps, P = skakning.spar(path)
    c = np.nanmean(P, 1) * 100
    return ryck(c)


def generera(m, wav, seed=1):
    x, sr = sf.read(str(wav), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    pcm = (resample_poly(x, 24000, sr) * 32767).clip(-32768, 32767).astype("<i2").tobytes()
    torch.manual_seed(seed)
    s = am.Session(m, 300)
    lat_ut, orig_j = [], m.justera

    def spara(lat10, gest=None, tyst=None):
        r = orig_j(lat10, gest, tyst)
        lat_ut.append(r.detach().clone())
        return r
    m.justera = spara
    frames = []
    try:
        for i in range(0, len(pcm), 9600):
            fin = i + 9600 >= len(pcm)
            s.lagg_ljud(pcm[i:i + 9600], "avatar")
            frames += s.step(fin)
    finally:
        m.justera = orig_j
    return torch.cat(lat_ut, 1), frames


def avkoda(m, lat, stab=True):
    out = []
    st = m.stabil
    if not stab:
        m.stabil = None
    try:
        with torch.no_grad(), m._ac():
            m.gest_av_spar = m.gest_av
            m.gest_av = True  # justera redan gjord: hoppa över den
            for i in range(0, lat.shape[1] - am.BLOCK + 1, am.BLOCK):
                out += m.decode(lat[:, i:i + am.BLOCK], None, np.zeros(am.BLOCK))
            m.gest_av = m.gest_av_spar
    finally:
        m.stabil = st
    return out


def jamna(lat, m, sigma=1.0, namn=("pitch", "yaw", "roll"), kausal=False):
    """Utjämnar rörelsen i huvudets riktningar (alfa-komponenterna som bär pitch/yaw/roll), munnen och ögonen lämnas."""
    from scipy.ndimage import gaussian_filter1d
    Q = m._Q()
    with torch.autocast("cuda", enabled=False):
        a = (lat[0].float() @ Q).cpu().numpy()
    B = m.rk["B"][:-1]  # (20, |mått|)
    cols = [m.rk_i[n] for n in namn]
    D = B[:, cols]                          # riktningar i alfa som ändrar huvudvinklarna
    P = D @ np.linalg.pinv(D)               # projektion på deras spann (20x20)
    head = a @ P
    if kausal:
        g = np.exp(-0.5 * (np.arange(int(4 * sigma) + 1) / sigma) ** 2)
        g /= g.sum()
        sm = np.array([sum(g[j] * head[max(0, i - j)] for j in range(len(g))) for i in range(len(head))])
    else:
        sm = gaussian_filter1d(head, sigma, axis=0, mode="nearest")
    a2 = a - head + sm
    d = torch.from_numpy(a2 - a).float().cuda() @ Q.T
    return lat + d[None].to(lat.dtype)


def main():
    klipp = sys.argv[1] if len(sys.argv) > 1 else "06_lang"
    UT.mkdir(parents=True, exist_ok=True)
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    wav = EVAL / "ljud" / f"{klipp}.wav"
    lat, frames = generera(m, wav)
    Q = m._Q()
    with torch.autocast("cuda", enabled=False):
        a = (lat[0].float() @ Q).cpu().numpy()
    pose = np.stack([m._mat(a, n) for n in ("pitch", "yaw", "roll")], 1)
    print(f"rörelsen (latenter): huvudvinklar ryck medel {ryck(pose)[0]:.3f}°, 95% {ryck(pose)[1]:.3f}° | alfa {ryck(a)[0]:.3f}")
    video(frames, UT / "bas.mp4")
    print("bildrutor (som servern):        ryck %.3f, 95%% %.3f" % pix(UT / "bas.mp4"))
    v = avkoda(m, lat, stab=False)
    video(v, UT / "utan_stab.mp4")
    print("utan stabilisering:             ryck %.3f, 95%% %.3f" % pix(UT / "utan_stab.mp4"))
    for sig, kaus in ((1.0, False), (1.5, False), (1.0, True), (2.0, True)):
        l2 = jamna(lat, m, sig, kausal=kaus)
        with torch.autocast("cuda", enabled=False):
            a2 = (l2[0].float() @ Q).cpu().numpy()
        p2 = np.stack([m._mat(a2, n) for n in ("pitch", "yaw", "roll")], 1)
        v = avkoda(m, l2)
        f = UT / f"jamn_{sig}_{'k' if kaus else 'n'}.mp4"
        video(v, f)
        print(f"huvudet utjämnat σ={sig} {'kausalt' if kaus else 'tvåsidigt'}: vinklar {ryck(p2)[0]:.3f}°, bildrutor ryck %.3f, 95%% %.3f" % pix(f))


if __name__ == "__main__" and sys.argv[1:2] not in (["riktningar"], ["dims"]):
    main()


def per_riktning():
    """Ryck per alfa-riktning: genererat tal mot Robins riktiga video (samma kodning, träningsdatat)."""
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    Q = m._Q()
    d = np.load(HERE / "private" / "trana" / "data.npz")
    real = [d[k].astype(np.float32) for k in d.files if k.endswith("_rd") and k.startswith("prata")]
    with torch.autocast("cuda", enabled=False):
        ar = [(torch.from_numpy(r).cuda() @ Q).cpu().numpy() for r in real]
    gen = []
    for k in ("06_lang", "03_glad", "10_jobb"):
        lat, _ = generera(m, EVAL / "ljud" / f"{k}.wav")
        with torch.autocast("cuda", enabled=False):
            gen.append((lat[0].float() @ Q).cpu().numpy())

    def stat(seqs):
        j = np.concatenate([np.abs(np.diff(s, 2, axis=0)) for s in seqs]).mean(0)
        v = np.concatenate([np.abs(np.diff(s, 1, axis=0)) for s in seqs]).mean(0)
        sd = np.concatenate(seqs).std(0)
        return j, v, sd
    jr, vr, sr_ = stat(ar)
    jg, vg, sg = stat(gen)
    B = m.rk["B"][:-1]
    names = list(m.rk_i)
    print("riktning: ryck gen/riktig | fart gen/riktig | spridning gen/riktig | mest kopplad till")
    for i in range(20):
        top = names[int(np.argmax(np.abs(B[i, [m.rk_i[n] for n in names]]) / (np.abs(B[:, [m.rk_i[n] for n in names]]).max(0) + 1e-9)))]
        print(f"  {i:2d}: {jg[i] / jr[i]:5.2f} | {vg[i] / vr[i]:5.2f} | {sg[i] / sr_[i]:5.2f} | {top}")
    print("totalt ryck gen/riktig:", round(float(jg.sum() / jr.sum()), 2), " ryck/fart gen", round(float((jg / vg).mean()), 3),
          "riktig", round(float((jr / vr).mean()), 3))


if __name__ == "__main__" and sys.argv[1:2] == ["riktningar"]:
    per_riktning()
    sys.exit(0)


def filtrera_dims(lat, m, dims, tau):
    """Kausalt lågpass (en pol, tidskonstant tau bilder) på utvalda alfa-riktningar; resten orört."""
    Q = m._Q()
    with torch.autocast("cuda", enabled=False):
        a = (lat[0].float() @ Q).cpu().numpy()
    g = 1.0 / (1.0 + tau)
    a2 = a.copy()
    st = a[0, dims].copy()
    for i in range(len(a)):
        st = st + g * (a[i, dims] - st)
        a2[i, dims] = st
    d = torch.from_numpy(a2 - a).float().cuda() @ Q.T
    return lat + d[None].to(lat.dtype)


def stela(path):
    fps, P = skakning.spar(path)
    rig = np.nanmean(P[:, [0, 1, 2, 3, 6, 7]], 1) * 100
    return ryck(rig)


def prova_dims():
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    UT.mkdir(parents=True, exist_ok=True)
    res = {}
    for klipp in ("06_lang", "03_glad"):
        lat, frames = generera(m, EVAL / "ljud" / f"{klipp}.wav")
        for namn, dims, tau in (("bas", [], 0), ("yaw3_t1", [4, 15, 16], 1.0), ("yaw3_t2", [4, 15, 16], 2.0),
                                ("yaw3_t3", [4, 15, 16], 3.0), ("yaw4_t2", [4, 13, 15, 16], 2.0)):
            l2 = filtrera_dims(lat, m, dims, tau) if dims else lat
            f = UT / f"{klipp}_{namn}.mp4"
            video(avkoda(m, l2), f)
            res.setdefault(namn, []).append(stela(f))
    print("stela punkter (riktig video: medel 0.075, 95% 0.247)")
    for namn, r in res.items():
        print(f"  {namn:8s} medel {np.mean([x[0] for x in r]):.3f}  95% {np.mean([x[1] for x in r]):.3f}")


if __name__ == "__main__" and sys.argv[1:2] == ["dims"]:
    prova_dims()
