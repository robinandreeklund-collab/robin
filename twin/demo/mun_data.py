"""Träningsdata för den personliga munskärpningen (mun_skarpa.py): par av MuseTalk-lik suddig ansiktsruta och skarp
ruta ur Robins 4K-inspelning. Körs i twin/demo/.venv:

  .venv\\Scripts\\python.exe mun_data.py ..\\private\\video\\inspelning_<id>.mp4

Per bildruta (var tredje, 25 bilder/s): MediaPipe-punkter -> samma ansiktsruta som MuseTalk (mp_preprocessing.face_box
+ extra marginal nedåt) -> skarp 512x512 (facit) och 256x256 som skickas genom MuseTalks VAE (kodning + avkodning,
precis den väg MuseTalks mun går) = indata. Sparas privat i twin/demo/private/mun_data/ (gitignorerad mapp).
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mp_preprocessing as mpp  # noqa: E402

OUT = HERE / "private" / "mun_data"
VAE = HERE / "MuseTalk" / "models" / "sd-vae"
STEG = 3          # var tredje bildruta
MARGINAL = 0.015  # MuseTalks extra_margin (10 px på ~660 px ruthöjd)


def main(video):
    OUT.mkdir(parents=True, exist_ok=True)
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(str(VAE)).to("cuda", torch.float16).eval()
    w, h = 2160, 3840
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", "fps=25", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-"], stdout=subprocess.PIPE)
    skarp, suddig, k, n = [], [], 0, 0
    batch = []

    def tom():
        if not batch:
            return
        x = torch.from_numpy(np.stack([cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in batch])).to("cuda")
        x = x.permute(0, 3, 1, 2).half() / 127.5 - 1
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
            y = vae.decode(lat / vae.config.scaling_factor).sample
        y = ((y.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        suddig.extend(cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in y)
        batch.clear()

    while True:
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        k += 1
        if k % STEG:
            continue
        fr = np.frombuffer(b, np.uint8).reshape(h, w, 3)
        pts = mpp._detect(cv2.resize(fr, (w // 4, h // 4)))
        if pts is None:
            continue
        x1, y1, x2, y2 = (np.array(mpp.face_box(pts * 4)))
        y2 = int(y2 + MARGINAL * (y2 - y1))
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 - x1 < 200:
            continue
        crop = fr[y1:y2, x1:x2]
        skarp.append(cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA))
        batch.append(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4))
        if len(batch) == 16:
            tom()
        n += 1
        if n % 500 == 0:
            print(f"  {n} par", flush=True)
    tom()
    p.wait()
    np.save(OUT / "skarp.npy", np.stack(skarp))
    np.save(OUT / "suddig.npy", np.stack(suddig))
    cv2.imwrite(str(OUT / "exempel.jpg"), np.hstack([cv2.resize(suddig[len(suddig) // 2], (512, 512)), skarp[len(skarp) // 2]]))
    print(f"klart: {len(skarp)} par -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
