"""Mäter tiden per steg i Ditto-renderingen (för realtiden). .venv\\Scripts\\python.exe fart.py"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ditto-talkinghead"))
sys.path.insert(0, str(HERE))
os.chdir(HERE / "ditto-talkinghead")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stream_pipeline_offline import StreamSDK  # noqa: E402

sdk = StreamSDK("./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "./checkpoints/ditto_pytorch")
sdk.setup(str(HERE / "private" / "robin_studio.png"), str(HERE / "private" / "_fart.mp4"), sampling_timesteps=10)
try:
    sdk.close()
except Exception:
    pass
si = sdk.source_info
xs, fs, M, rgb = si["x_s_info_lst"][0], si["f_s_lst"][0], si["M_c2o_lst"][0], si["img_rgb_lst"][0]
a2m, ms = sdk.audio2motion, sdk.motion_stitch
kp = a2m.s_kp_cond.copy()
feat = np.zeros((80, 1024), np.float32)
cond = sdk.condition_handler(feat, 0)[None]


def tid(namn, fn, n=10):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        r = fn()
    torch.cuda.synchronize()
    print(f"{namn:12s} {(time.perf_counter() - t) / n * 1000:7.1f} ms", flush=True)
    return r


pred = tid("lmdm(80)", lambda: a2m.lmdm(kp, cond, 10)[0], 5)
xd = a2m.cvt_fmt(pred[:1][None])[0]
x_s, x_d = tid("stitch", lambda: ms(xs, xd))
f3d = tid("warp", lambda: sdk.warp_f3d(fs, x_s, x_d))
img = tid("decode", lambda: sdk.decode_f3d(f3d))
tid("putback", lambda: sdk.putback(rgb, img, M))
print("typer:", type(f3d), getattr(f3d, "shape", None), type(img), getattr(img, "shape", None))
print("warp-modell:", type(sdk.warp_f3d.warp_net), "decoder:", type(sdk.decode_f3d.decoder))

with torch.autocast("cuda", dtype=torch.float16):
    tid("warp fp16", lambda: sdk.warp_f3d(fs, x_s, x_d))
    img16 = tid("decode fp16", lambda: sdk.decode_f3d(f3d))
print("skillnad fp16 mot fp32 (medel, 0-255):", float(np.abs(img16.astype(np.float32) - img.astype(np.float32)).mean()))
