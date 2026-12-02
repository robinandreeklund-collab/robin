"""Träningsdata för att lära Avatar Forcing Robins egen rörelsestil (finjustering med LoRA, trana.py).

Ur Robins videor (twin/private/video/, gitignorerat): talavsnitten (inspelningens "prata"/"mening", och hela den
andra videon). Per avsnitt:
  - ett fast utsnitt (inte per bild, så att huvudets riktiga rörelser är kvar) där ansiktet har samma storlek och läge
    som i referensbilden (robin_v5): då betyder rörelsekoderna samma sak som när motorn ritar v5
  - rörelsekoden per bild: motion_autoencoder.enc.enc_motion -> dec.direction (samma som repot gör med användarens video)
  - ljudvillkoret: modellens ljudkodare (wav2vec2 + projektion) över hela avsnittet
Skriver private/trana/data.npz.

  .venv\\Scripts\\python.exe trana_data.py
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

import af_motor as am

HERE = Path(__file__).resolve().parent
VID = HERE.parent / "private" / "video"
UT = HERE / "private" / "trana"
FPS = 25


def avsnitt():
    """[(video, start, slut, namn)] med tal."""
    out = []
    rec = VID / "inspelning_20261130_192402.mp4"
    meta = json.loads((VID / "inspelning_20261130_192402.json").read_text(encoding="utf-8"))
    for s in meta["steg"]:
        if s["typ"] in ("prata", "mening"):
            out.append((rec, s["start"], s["slut"], s["id"]))
    v2 = VID / "20261130_145831.mp4"
    if v2.exists():
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(v2)],
                                 capture_output=True, text=True).stdout)
        for i, t in enumerate(np.arange(0, d - 10, 45)):  # i bitar om 45 s
            out.append((v2, float(t), float(min(d, t + 45)), f"video2_{i}"))
    return out


def bilder(video, start, slut, bredd=1080):
    """Bildrutor (BGR) i 25 fps, nerskalade till bredd px (ffmpeg roterar mobilvideo själv)."""
    vf = f"fps={FPS},scale={bredd}:-2"
    prov = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video), "-vf", vf, "-frames:v", "1",
                           "-f", "image2pipe", "-vcodec", "png", "pipe:1"], capture_output=True, check=True).stdout
    H = cv2.imdecode(np.frombuffer(prov, np.uint8), 1).shape[0]
    pr = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-to", str(slut), "-i", str(video), "-vf", vf,
                         "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"], capture_output=True, check=True)
    f = np.frombuffer(pr.stdout, np.uint8)
    nb = len(f) // (bredd * H * 3)
    return f[:nb * bredd * H * 3].reshape(nb, H, bredd, 3)


def ljud(video, start, slut):
    pr = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-to", str(slut), "-i", str(video), "-vn", "-ac", "1",
                         "-ar", "16000", "-f", "f32le", "pipe:1"], capture_output=True, check=True)
    return np.frombuffer(pr.stdout, np.float32)


def ansikte(lm, f):
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    p, h, w = r.face_landmarks[0], f.shape[0], f.shape[1]
    return np.array([(p[234].x + p[454].x) / 2 * w, (p[33].y + p[263].y + p[152].y) / 3 * h, (p[454].x - p[234].x) * w])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    UT.mkdir(parents=True, exist_ok=True)
    m = am.Motor(str(HERE / "private" / "robin_v5.jpg"))
    side_ref = m.box[2] - m.box[0]
    g = m.still_geo  # referensens ansikte i rutan: mitt x, mitt y, bredd (px i rutan)
    fx, fy, fw = g[0] / side_ref, g[1] / side_ref, g[2] / side_ref
    print(f"referens: ansiktet {fw:.3f} av rutan, mitt ({fx:.3f}, {fy:.3f})", flush=True)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(HERE.parent / "gaussian" / "face_landmarker.task")), num_faces=1))
    G = m.G
    data = {}
    for video, start, slut, namn in avsnitt():
        fr = bilder(video, start, slut)
        a = ljud(video, start, slut)
        n = min(len(fr), int(len(a) / 16000 * FPS))
        if n < 60:
            continue
        geo = [ansikte(lm, fr[i]) for i in range(0, n, 5)]
        geo = np.array([x for x in geo if x is not None])
        cx, cy, w = np.median(geo, 0)
        side = int(round(w / fw))
        x0, y0 = int(round(cx - fx * side)), int(round(cy - fy * side))
        PADV = side
        rd = []
        with torch.no_grad(), m._ac():
            for i in range(0, n, 50):
                crops = []
                for f in fr[i:min(n, i + 50)]:
                    fp = cv2.copyMakeBorder(f, PADV, PADV, PADV, PADV, cv2.BORDER_REPLICATE)
                    c = fp[y0 + PADV:y0 + PADV + side, x0 + PADV:x0 + PADV + side]
                    c = cv2.resize(c, (512, 512), interpolation=cv2.INTER_AREA)
                    crops.append(m._user_tensor(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                x = torch.cat(crops).cuda()
                r = G.motion_autoencoder.dec.direction(G.motion_autoencoder.enc.enc_motion(x))
                rd.append(r.float().cpu())
            rd = torch.cat(rd).numpy()
            av = m.dp.wav2vec_preprocessor(a, sampling_rate=16000, return_tensors="pt").input_values
            wa = G.audio_encoder.inference(av.cuda(), seq_len=n)[0].float().cpu().numpy()
        if namn.startswith("prata_dag"):  # spara en kontrollbild av utsnittet
            c = cv2.copyMakeBorder(fr[n // 2], PADV, PADV, PADV, PADV, cv2.BORDER_REPLICATE)
            cv2.imwrite(str(UT / "utsnitt.jpg"), cv2.resize(c[y0 + PADV:y0 + PADV + side, x0 + PADV:x0 + PADV + side], (384, 384)))
        data[namn + "_rd"] = rd.astype(np.float16)
        data[namn + "_wa"] = wa.astype(np.float16)
        print(f"{namn}: {n} bilder ({n / FPS:.0f} s), utsnitt {side} px", flush=True)
    data["r_s"] = m.r_s.float().cpu().numpy()
    np.savez(UT / "data.npz", **data)
    print("sparat", UT / "data.npz", flush=True)


if __name__ == "__main__":
    main()
