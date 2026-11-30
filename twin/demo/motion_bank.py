"""Rörelsebank från ett foto: tomgång + styrbara gester, renderade med LivePortrait.

Allt börjar och slutar i fotots egen pose ("neutral"):
- Tomgången byggs av korta, mjuka rörelser (0,9–1,7 s) som var och en börjar och slutar i neutral. Gränserna
  mellan dem är punkter där en gest kan hakas in utan att huvudet hoppar. Hela tomgången loopar sömlöst.
- Varje gest (titta höger, nicka ...) börjar och slutar också i neutral.

Utdata: en video (tomgång följd av gesterna) och en manifestfil som face_server.py läser.
  python motion_bank.py private/robin_1024.jpg private/rorelsebank.mp4
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from idle_motion import FPS, LIVEPORTRAIT, blink_curve

# Gester: (pitch, yaw, roll) i grader per nyckelpunkt. Vridningar är sedda från Robin själv:
# "titta höger" = Robins höger, alltså åt vänster i bild. Tecknen kalibreras med --kalibrera.
GESTURES = {
    "titta_hoger":   {"pose": (0, 1, 0),   "amp": 18, "hold": 1.6},
    "titta_vanster": {"pose": (0, -1, 0),  "amp": 18, "hold": 1.6},
    "titta_upp":     {"pose": (-1, 0, 0),  "amp": 12, "hold": 1.4},
    "titta_ner":     {"pose": (1, 0, 0),   "amp": 12, "hold": 1.4},
    "luta_huvudet":  {"pose": (0, 0, 1),   "amp": 9,  "hold": 1.4},
    "nicka":         {"osc": (1, 0, 0),    "amp": 6,  "cycles": 2, "period": 0.6},
    "skaka_huvudet": {"osc": (0, 1, 0),    "amp": 9,  "cycles": 2, "period": 0.7},
}
YAW_SIGN = -1.0  # kalibrerat 2026-11-30: negativ yaw i LivePortrait vänder Robin åt sin höger (vänster i bild)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def gesture_curve(spec):
    """(n, 3) vinklar i grader för en gest som börjar och slutar i 0 med hastighet 0."""
    if "pose" in spec:
        up, hold, down = int(0.45 * FPS), int(spec["hold"] * FPS), int(0.55 * FPS)
        env = np.concatenate([smoothstep(np.linspace(0, 1, up)), np.ones(hold), 1 - smoothstep(np.linspace(0, 1, down))])
        return env[:, None] * np.array(spec["pose"], float)[None] * spec["amp"]
    n = int(spec["cycles"] * spec["period"] * FPS)
    t = np.arange(n) / n
    wave = np.sin(2 * np.pi * spec["cycles"] * t) * np.sin(np.pi * t) ** 0.7  # mjukt in och ut
    return wave[:, None] * np.array(spec["osc"], float)[None] * spec["amp"]


def idle_curve(seconds, rng, amp=2.5):
    """Tomgång av segment som börjar och slutar i neutral. Returnerar vinklar (n, 3) och segmentgränser."""
    poses, bounds, total = [], [0], 0
    while total < seconds * FPS:
        n = int(rng.uniform(0.9, 1.7) * FPS)  # korta segment: en gest startar inom ca 1 s
        t = np.arange(n) / n
        env = np.sin(np.pi * t) ** 2
        still = rng.random() < 0.3  # ibland nästan helt stilla, som när man lyssnar
        a = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-1, 1), rng.uniform(-0.4, 0.4)]) * amp * (0.3 if still else 1)
        poses.append(env[:, None] * a[None])
        total += n
        bounds.append(total)
    return np.concatenate(poses), bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=24)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--kalibrera", action="store_true", help="rendera bara en bild med +20 grader yaw")
    args = ap.parse_args()
    image, out = str(Path(args.image).resolve()), str(Path(args.out).resolve())

    sys.stdout.reconfigure(encoding="utf-8")
    import torch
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
    eye = lambda r: lp.retarget_eye(x_s, lp.calc_combined_eye_ratio([[r]], lmk))  # noqa: E731
    open_delta = eye(open_ratio)

    def frame(p, y, r, blink):
        R_d = get_rotation_matrix(info["pitch"] + p, info["yaw"] + y, info["roll"] + r)
        x_d = info["scale"] * (info["kp"] @ ((R_d @ R_s.permute(0, 2, 1)) @ R_s) + info["exp"]) + info["t"]
        if blink > 0:
            x_d = x_d + eye(open_ratio * (1 - 0.95 * blink)) - open_delta
        x_d = lp.stitching(x_s, x_d)
        return paste_back(lp.parse_output(lp.warp_decode(f_s, x_s, x_d)["out"])[0], crop["M_c2o"], img, mask)

    if args.kalibrera:
        with torch.no_grad():
            imageio.imwrite(out, np.concatenate([frame(0, -20, 0, 0), frame(0, 0, 0, 0), frame(0, 20, 0, 0)], axis=1))
        print("kalibrering: vänster = yaw -20, mitten = 0, höger = yaw +20 ->", out)
        return

    rng = np.random.default_rng(args.seed)
    idle, bounds = idle_curve(args.seconds, rng)
    parts, manifest = [idle], {"fps": FPS, "idle": [0, len(idle)], "bounds": bounds, "gestures": {}}
    pos = len(idle)
    for name, spec in GESTURES.items():
        c = gesture_curve(spec)
        manifest["gestures"][name] = [pos, len(c)]
        parts.append(c)
        pos += len(c)
    poses = np.concatenate(parts)
    poses[:, 1] *= YAW_SIGN
    blinks = blink_curve(len(poses), rng)
    for name, (s, n) in manifest["gestures"].items():  # inga blinkningar mitt i en nick/skakning
        if name in ("nicka", "skaka_huvudet"):
            blinks[s:s + n] = 0
    print(f"{len(poses)} bilder: tomgång {len(idle)} ({len(bounds) - 1} segment), gester {len(GESTURES)}", flush=True)

    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=9, macro_block_size=2)
    with torch.no_grad():
        for i, (p, y, r) in enumerate(poses):
            writer.append_data(frame(p, y, r, blinks[i]))
            if i % 200 == 0:
                print(f"bild {i}/{len(poses)}", flush=True)
    writer.close()
    Path(out).with_suffix(".json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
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
    os._exit(code)
