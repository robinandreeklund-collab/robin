"""Träningsdata för en egen munförbättrare (research/nattplan-latens-2026-12-06.md, modellistan punkt 3).

Real-ESRGAN (sr.py) skalar upp munrutan ur modellens 512-bild men vet inte hur Robins läppar, skäggstubb och tänder
ser ut. Här paras varje riktig bildruta ur Robins 4K-videor (twin/private/video/, lokalt, aldrig i git) med modellens
bild av samma pose:

  riktig bild -> fast ansiktsutsnitt (som trana_data.py) -> rörelsekod -> modellens avkodare med v5-fotot -> 512-bild
  munrutan ur 512-bilden (112x180)            = indata, precis det uppskalaren får i drift
  samma mun ur den riktiga bilden i 4 ggr     = facit, lagd över modellens mun med läpparnas landmärken (likformig
  upplösning (448x720)                          avbildning), så att detaljerna hamnar på rätt ställe

Skriver private/munforb/data_{namn}.npz (lr, hr, fel = landmärkenas restfel i 512-pixlar) per avsnitt.

  twin/gpu/.venv/Scripts/python.exe twin/avatarforcing/munforb_data.py   (röst och ansikte stoppade: egen motor)
"""
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402
import trana_data as td  # noqa: E402

UT = HERE / "private" / "munforb"
FPS_UT = 5
# läppar, mungipor, näsa, haka: punkter som följer munnen
PUNKTER = [61, 291, 0, 17, 13, 14, 37, 267, 84, 314, 78, 308, 2, 98, 327, 152, 164, 393, 167]


def las_bilder(video, start, slut, fps, bredd=None):
    """Generator över bildrutor (BGR). bredd None = videons egen upplösning."""
    vf = f"fps={fps}" + (f",scale={bredd}:-2" if bredd else "")
    prov = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video), "-vf", vf, "-frames:v", "1",
                           "-f", "image2pipe", "-vcodec", "png", "pipe:1"], capture_output=True, check=True).stdout
    H, W = cv2.imdecode(np.frombuffer(prov, np.uint8), 1).shape[:2]
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(start), "-to", str(slut), "-i", str(video), "-vf", vf,
                           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"], stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = pr.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    pr.wait()


def punkter(lm, bgr):
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    h, w = bgr.shape[:2]
    p = r.face_landmarks[0]
    return np.array([[p[i].x * w, p[i].y * h] for i in PUNKTER], np.float32)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    UT.mkdir(parents=True, exist_ok=True)
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    x0m, y0m, x1m, y1m = m.mun_ruta
    print("munruta", m.mun_ruta, flush=True)
    side_ref = m.box[2] - m.box[0]
    g = m.still_geo
    fx, fy, fw = g[0] / side_ref, g[1] / side_ref, g[2] / side_ref
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(HERE.parent / "gaussian" / "face_landmarker.task")), num_faces=1))
    G = m.G
    tot = 0
    for video, start, slut, namn in td.avsnitt():
        if (UT / f"data_{namn}.npz").exists():
            continue
        # ansiktets läge i avsnittet (liten bild räcker), i andelar av bildens bredd
        geo, Wl = [], 540
        for f in las_bilder(video, start, slut, 1, Wl):
            a = td.ansikte(lm, f)
            if a is not None:
                geo.append(a)
        if len(geo) < 3:
            continue
        cx, cy, w = np.median(np.array(geo), 0) / Wl
        lr, hr, fel, crops, reals = [], [], [], [], []

        def kor():
            x = torch.cat(crops).cuda()
            with torch.no_grad(), m._ac():
                rd = G.motion_autoencoder.dec.direction(G.motion_autoencoder.enc.enc_motion(x))
                lat = rd[None]
                if lat.shape[1] < am.BLOCK:
                    lat = torch.cat([lat, lat[:, -1:].expand(-1, am.BLOCK - lat.shape[1], -1)], 1)
                img, _ = m._dec_flode(lat)
            img = ((img.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()[:len(crops)]
            for gen, (real, side) in zip(img, reals):
                gb = cv2.cvtColor(gen, cv2.COLOR_RGB2BGR)
                pg = punkter(lm, cv2.resize(gb, (1024, 1024), interpolation=cv2.INTER_CUBIC))
                pr_ = punkter(lm, cv2.resize(real, (1024, 1024), interpolation=cv2.INTER_AREA))
                if pg is None or pr_ is None:
                    continue
                pg, pr_ = pg / 2, pr_ / 2  # 512-koordinater
                A, _ = cv2.estimateAffinePartial2D(pr_, pg, method=cv2.LMEDS)
                if A is None:
                    continue
                rest = float(np.abs(pr_ @ A[:, :2].T + A[:, 2] - pg).mean())
                # riktig bild (side px) -> modellens 512-koordinater -> munrutan i 4 ggr
                S = np.diag([512 / side, 512 / side, 1.0])
                A3 = np.vstack([A, [0, 0, 1]])
                T = np.array([[4, 0, -4 * x0m], [0, 4, -4 * y0m], [0, 0, 1]], np.float64)
                M = (T @ A3 @ S)[:2]
                hi = cv2.warpAffine(real, M, (4 * (x1m - x0m), 4 * (y1m - y0m)), flags=cv2.INTER_AREA if side > 2400 else cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
                lr.append(gb[y0m:y1m, x0m:x1m].copy())
                hr.append(hi)
                fel.append(rest)
            crops.clear()
            reals.clear()

        for f in las_bilder(video, start, slut, FPS_UT):
            H, W = f.shape[:2]
            side = int(round(w * W / fw))
            x0, y0 = int(round(cx * W - fx * side)), int(round(cy * W - fy * side))
            fp = cv2.copyMakeBorder(f, side, side, side, side, cv2.BORDER_REPLICATE)
            c = fp[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side].copy()
            crops.append(m._user_tensor(cv2.cvtColor(cv2.resize(c, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
            reals.append((c, side))
            if len(crops) == am.BLOCK:
                kor()
        if crops:
            kor()
        if lr:
            np.savez(UT / f"data_{namn}.npz", lr=np.stack(lr), hr=np.stack(hr), fel=np.array(fel, np.float32))
            tot += len(lr)
            print(f"{namn}: {len(lr)} par, utsnitt {side} px, restfel median {np.median(fel):.2f} px (512)", flush=True)
    print("klart,", tot, "par", flush=True)


if __name__ == "__main__":
    main()
