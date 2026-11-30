"""Tomgångsrörelse från ett foto: lugna huvudrörelser och blinkningar, utan någon annans video.

LivePortraits retargeting styr huvudets vinklar och ögonens öppning direkt (som reglagen i dess Gradio-app).
Här genereras kurvorna själva:
- Huvudet: långsamma, mjuka svängningar (summa av sinusar med slumpad fas), några få grader.
- Blinkningar: ca 0,2 s, med 2–6 s mellanrum och ibland en dubbelblink.

Resultatet blir en 25 fps-video som MuseTalk sedan läppsynkar (run_demo.py).
Användning:
  python idle_motion.py private/robin_1024.jpg private/robin_tomgang.mp4 --seconds 20
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIVEPORTRAIT = HERE / "LivePortrait"
FPS = 25


def head_curves(n, rng, amp_deg):
    """Mjuka vinkelkurvor (pitch, yaw, roll) i grader, lugna nog att se ut som någon som sitter och lyssnar."""
    t = np.arange(n) / FPS
    curves = []
    for amp in (amp_deg * 0.6, amp_deg, amp_deg * 0.4):  # nicka lite, vrida mest, luta minst
        c = np.zeros(n)
        for freq, weight in ((0.07, 1.0), (0.13, 0.6), (0.23, 0.3)):
            c += weight * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
        c -= c[0]  # börja i fotots egen pose
        curves.append(amp * c / 1.9)
    return curves


def blink_curve(n, rng):
    """0 = öppet, 1 = stängt. Snabb stängning, lite långsammare öppning."""
    b = np.zeros(n)
    i = int(rng.uniform(1.0, 2.5) * FPS)
    while i < n:
        for start in [i] + ([i + int(0.35 * FPS)] if rng.random() < 0.15 else []):
            close, hold, open_ = 2, 1, 3  # bilder: ca 80 + 40 + 120 ms
            shape = np.concatenate([np.linspace(0.3, 1, close), np.ones(hold), np.linspace(0.7, 0, open_)])
            end = min(n, start + len(shape))
            b[start:end] = np.maximum(b[start:end], shape[:end - start])
        i += int(rng.uniform(2.0, 6.0) * FPS)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--amp", type=float, default=2.5, help="största huvudvridning i grader")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    image, out = str(Path(args.image).resolve()), str(Path(args.out).resolve())

    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    if torch.version.hip:
        torch.backends.cudnn.enabled = False  # MIOpens batchnorm kraschar på gfx1151
    os.chdir(LIVEPORTRAIT)
    sys.path.insert(0, str(LIVEPORTRAIT))
    import imageio
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_wrapper import LivePortraitWrapper
    from src.utils.camera import get_rotation_matrix
    from src.utils.crop import paste_back, prepare_paste_back
    from src.utils.cropper import Cropper
    from src.utils.io import load_image_rgb, resize_to_limit

    cfg = InferenceConfig()
    lp = LivePortraitWrapper(inference_cfg=cfg)
    cropper = Cropper(crop_cfg=CropConfig())
    dev = lp.device

    img = resize_to_limit(load_image_rgb(image), cfg.source_max_dim, cfg.source_division)
    crop = cropper.crop_source_image(img, cropper.crop_cfg)
    I_s = lp.prepare_source(crop["img_crop_256x256"])
    info = lp.get_kp_info(I_s)
    f_s = lp.extract_feature_3d(I_s)
    x_s = lp.transform_keypoint(info)
    mask = prepare_paste_back(cfg.mask_crop, crop["M_c2o"], dsize=(img.shape[1], img.shape[0]))
    lmk = crop["lmk_crop"]
    R_s = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
    open_ratio = float(np.mean(lp.calc_ratio([lmk])[0][0]))

    def eye_delta(ratio):
        return lp.retarget_eye(x_s, lp.calc_combined_eye_ratio([[ratio]], lmk))

    open_delta = eye_delta(open_ratio)  # dras av så att öppna ögon blir exakt som i fotot

    n = int(args.seconds * FPS)
    rng = np.random.default_rng(args.seed)
    pitch, yaw, roll = head_curves(n, rng, args.amp)
    blink = blink_curve(n, rng)
    print(f"{n} bilder, {int((np.diff((blink > 0.5).astype(int)) == 1).sum())} blinkningar, ögonkvot {open_ratio:.3f}")

    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=9, macro_block_size=2)
    with torch.no_grad():
        for i in range(n):
            R_d = get_rotation_matrix(info["pitch"] + pitch[i], info["yaw"] + yaw[i], info["roll"] + roll[i])
            R_new = (R_d @ R_s.permute(0, 2, 1)) @ R_s
            x_d = info["scale"] * (info["kp"] @ R_new + info["exp"]) + info["t"]
            if blink[i] > 0:
                x_d = x_d + eye_delta(open_ratio * (1 - 0.95 * blink[i])) - open_delta
            x_d = lp.stitching(x_s, x_d)
            frame = lp.parse_output(lp.warp_decode(f_s, x_s, x_d)["out"])[0]
            writer.append_data(paste_back(frame, crop["M_c2o"], img, mask))
            if i % 100 == 0:
                print(f"bild {i}/{n}", flush=True)
    writer.close()
    print("klar:", out)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # processen kan annars hänga vid avslut efter GPU-arbete på Windows/ROCm
