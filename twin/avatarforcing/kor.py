"""Prov av Avatar Forcing (CVPR 2026, github.com/TaekyungKi/AvatarForcing) med Robins bild.

Avatar Forcing styr ett porträtt med tre saker: avatarens eget ljud (tal), användarens ljud och användarens video
(reaktioner: nickar, leenden, skratt medan någon annan pratar). Här körs det med torch 2.11/cu128 (5090) i stället
för repots torch 2.0.1, med två rättelser: videon sparas med ffmpeg (torchvision.io.write_video finns inte längre)
och transformers 4.46 (4.30 laddade inte wav2vec2:s positionsfaltning med nya torch: slumpvikter = dålig läppsynk).

  .venv\\Scripts\\python.exe kor.py --bild private\\robin_v4.png --avatar_ljud x.wav [--user_ljud u.wav --user_video dir/]
      [--ut private\\prov.mp4] [--nfe 10]

Utan --avatar_ljud: tystnad (ren lyssnare). Utan --user_*: bara tal.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE / "AvatarForcing"
sys.path.insert(0, str(REPO))
START = Path.cwd()  # sökvägar i argumenten gäller härifrån
os.chdir(REPO)

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import inference as af  # noqa: E402


def tyst_wav(sek: float, path: Path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(sek * 16000), np.int16).tobytes())


def spara(vid: torch.Tensor, ut: Path, ljud: str | None, fps: int = 25):
    v = vid.permute(0, 2, 3, 1).detach().float().clamp(-1, 1).cpu().numpy()
    v = ((v + 1) / 2 * 255).round().astype(np.uint8)  # (repot sträckte min..max per video: ändrade färgerna)
    h, w = v.shape[1:3]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "pipe:0"]
    if ljud:
        cmd += ["-i", ljud, "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(ut)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(v.tobytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bild", required=True)
    ap.add_argument("--avatar_ljud")
    ap.add_argument("--user_ljud", default="")
    ap.add_argument("--user_video", default="")
    ap.add_argument("--sek", type=float, default=10, help="längd när avatarens ljud är tystnad")
    ap.add_argument("--ut", default=str(HERE / "private" / "prov.mp4"))
    ap.add_argument("--ljud_i_video", default="", help="ljudet som läggs i videon (standard: avatarens)")
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--a_cfg", type=float, default=2.0)
    ap.add_argument("--u_cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=25)
    ap.add_argument("--varv", type=int, default=1)
    a = ap.parse_args()
    for k in ("bild", "avatar_ljud", "user_ljud", "user_video", "ut", "ljud_i_video"):
        if getattr(a, k):
            setattr(a, k, str((START / getattr(a, k)).resolve()))

    af.seed_everything(a.seed)
    opt = OmegaConf.merge(OmegaConf.load("configs/inference.yaml"), OmegaConf.create({
        "mae_ckpt_path": "pretrained_dir/motion_autoencoder.pth", "ckpt_path": "pretrained_dir/flow_transformer.pth",
        "result_dir": str(HERE / "private"), "rank": 0, "ngpus": 1}))
    af.opt = opt  # inference.py läser den globala opt i init_network
    t0 = time.time()
    agent = af.InferenceAgent(opt)
    print(f"laddat på {time.time() - t0:.1f} s", flush=True)

    # Modellen kräver alla tre: saknas något fylls det med tystnad / en stillastående användare
    tmp = Path(tempfile.gettempdir()) / "af_prov"
    tmp.mkdir(exist_ok=True)
    avatar_ljud = a.avatar_ljud
    if not avatar_ljud:
        avatar_ljud = str(tmp / "tyst_avatar.wav")
        sek = a.sek
        if a.user_ljud:
            sek = sf.info(a.user_ljud).duration
        tyst_wav(sek, Path(avatar_ljud))
    sek = sf.info(avatar_ljud).duration
    user_ljud = a.user_ljud
    if not user_ljud:
        user_ljud = str(tmp / "tyst_user.wav")
        tyst_wav(sek, Path(user_ljud))
    user_video = a.user_video
    if not user_video:  # en neutral, stillastående användare: första bilden i repots exempel, upprepad
        import shutil
        user_video = tmp / "still"
        shutil.rmtree(user_video, ignore_errors=True)
        user_video.mkdir()
        src = sorted((REPO / "data" / "user").glob("*.jpg"))[0]
        for i in range(int(sek * 25) + 25):
            shutil.copy(src, user_video / f"{i:05d}.jpg")
    data = agent.data_processor.preprocess(str(Path(a.bild).resolve()), str(Path(avatar_ljud).resolve()),
                                           str(Path(user_ljud).resolve()), str(Path(user_video).resolve()))
    for varv in range(a.varv):  # varv > 1: första varvet värmer upp (cuDNN, minne); tiden gäller sista varvet
        torch.cuda.synchronize()
        t1 = time.time()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            d_hat = agent.G.inference(data=data, a_cfg_scale=a.a_cfg, u_cfg_scale=a.u_cfg, nfe=a.nfe, seed=a.seed,
                                      use_kv_cache=True)["d_hat"]
        torch.cuda.synchronize()
        dt = time.time() - t1
    n = d_hat.shape[0]
    print(f"genererat {n} bilder ({n / 25:.1f} s video) på {dt:.1f} s = {dt / n * 1000:.0f} ms/bild "
          f"({n / 25 / dt:.1f}x realtid), {d_hat.shape[-1]}px", flush=True)
    ut = Path(a.ut)
    ut.parent.mkdir(parents=True, exist_ok=True)
    spara(d_hat, ut, a.ljud_i_video or (a.avatar_ljud or None))
    print("sparat", ut, flush=True)


if __name__ == "__main__":
    main()
