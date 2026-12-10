r"""Jämför vox_snabb.py med VoxCPM2:s egen kod på processorn (float32, samma brus). Rör inte grafikkortet.

  set CUDA_VISIBLE_DEVICES=-1
  ..\gpu\.venv\Scripts\python.exe test_vox_snabb.py [katalog med ljud/ om den inte ligger här]
"""
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["VOX_INT8"] = "0"  # testet jämför med paketets egen väg, i samma precision
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
LJUD = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "ljud"
sys.path.insert(0, str(HERE))
import vox_snabb  # noqa: E402


def fel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((b ** 2).mean()) + 1e-12))


@torch.no_grad()
def main():
    from huggingface_hub import snapshot_download
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    torch.set_num_threads(16)
    tm = VoxCPM2Model.from_local(snapshot_download("openbmb/VoxCPM2"), optimize=False, device="cpu").float().eval()
    tm.config.dtype = "float32"
    for lm in (tm.base_lm, tm.residual_lm):
        lm.setup_cache(1, 1024, "cpu", torch.float32)
    s = vox_snabb.Snabb(tm)
    ok = True

    # 1. avkodaren och omsamplingen, samma latenter bit för bit
    z = torch.randn(1, 64, 40)
    with tm.audio_vae.streaming_decode() as d:
        a48 = np.concatenate([d.decode_chunk(z[..., i:i + 4]).flatten().numpy() for i in range(0, 40, 4)])
    s.avk.nollstall()
    b = np.concatenate([s.avk(z[..., i:i + 4]).numpy() for i in range(0, 40, 4)])
    hel = resample_poly(a48, 1, 2)
    e = fel(b[10:], hel[:-10])
    print(f"avkodare + omsampling mot hela ljudet omsamplat på en gång: relativt fel {e:.1e}")
    ok &= e < 1e-4

    # 2. hela vägen: samma röst, text och brus
    ref, txt = LJUD / "referens_video.wav", (LJUD / "referens_video.txt").read_text(encoding="utf-8").strip()
    glad = LJUD / "humor" / "glad.wav"
    roster = {"robin": dict(prompt_wav_path=str(ref), prompt_text=txt, reference_wav_path=str(ref)),
              "glad": dict(prompt_wav_path=str(ref), prompt_text=txt, reference_wav_path=str(glad)),
              "bara klipp": dict(reference_wav_path=str(ref)), "egen röst": None}
    cache = {k: tm.build_prompt_cache(**v) if v else None for k, v in roster.items()}
    n = 8
    for nyckel, text in (("robin", "Hej! Vad kul att du hörde av dig."), ("robin", "Ja, det kan vi göra på torsdag."),
                         ("glad", "Men vad roligt!"), ("robin", "Okej."), ("bara klipp", "Hello, nice to meet you."),
                         ("egen röst", "Hello, nice to meet you.")):
        torch.manual_seed(3)
        g = tm._generate_with_prompt_cache(target_text=text, prompt_cache=cache[nyckel], min_len=2, max_len=n,
                                           inference_timesteps=6, cfg_value=2.0, retry_badcase=False, streaming=True)
        t0 = time.perf_counter()
        a = [(w.flatten().numpy(), f[-1].flatten().numpy()) for w, _, f in g]
        t1 = time.perf_counter()
        torch.manual_seed(3)
        b, lat = [], []
        for w in s.tala(text, nyckel, cache[nyckel], 6, 2.0, max_len=n):
            b.append(w)
            lat.append(s.forra.flatten().numpy().copy())
        t2 = time.perf_counter()
        e = [fel(y, x[1]) for x, y in zip(a, lat)]
        hel = resample_poly(np.concatenate([x[0] for x in a]), 1, 2)
        el = fel(np.concatenate(b)[10:], hel[:-10])
        lika = len(a) == len(b)
        print(f"{nyckel:10s} {len(a)} mot {len(b)} bitar, latentfel {' '.join(f'{x:.0e}' for x in e)}, ljudfel {el:.1e} "
              f"({t1 - t0:.1f} s mot {t2 - t1:.1f} s): {text}", flush=True)
        ok &= lika and max(e) < 0.02 and el < 0.05
    print("LIKA" if ok else "SKILJER SIG")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
