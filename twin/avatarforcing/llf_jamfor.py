"""Jämförelsevideo: samma bild och samma ljud, bara rörelsestilen skiljer.

  riktig (Robins LLF-video) | gammal stil (private/trana/lora.pt) | ny stil (private/trana_llf/lora.pt)

Ljudet är "Berätta ett minne" ur varv 2, som hölls utanför träningen. Skriver private/demo/llf_stil_jamforelse.mp4
(gitignorerat). Körs via llf_trana.py jamfor [sekunder].
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import af_motor as am
import llf_trana as lt

H = 720


def ljud_ur(mov, start, sek):
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(sek), "-i", str(mov), "-vn", "-ac", "1",
                        "-ar", "24000", "-f", "s16le", "pipe:1"], capture_output=True, check=True).stdout
    return r


def riktiga(mov, start, sek, n):
    dim = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(mov)], capture_output=True, text=True).stdout.strip().split(",")
    w = int(round(int(dim[0]) * H / int(dim[1]) / 2)) * 2
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(sek), "-i", str(mov), "-vf",
                        f"fps=25,scale={w}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                       capture_output=True, check=True).stdout
    f = np.frombuffer(r, np.uint8)
    k = len(f) // (H * w * 3)
    f = f[:k * H * w * 3].reshape(k, H, w, 3)
    return [f[min(i, k - 1)] for i in range(n)]


def rendera(m, pcm):
    s = am.Session(m, 300)
    frames = []
    bit = 24000 * 2 // 5
    for i in range(0, len(pcm), bit):
        s.lagg_ljud(pcm[i:i + bit])
        frames += s.step(final=False)
    frames += s.step(final=True)
    svans, _ = s.avsluta()
    return frames + svans


def text(f, t):
    f = f.copy()
    cv2.putText(f, t, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(f, t, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return f


def main(sek=25.0):
    tag = lt.senaste_tagningar(lt.LLF / "2026-12-07")
    mov, start, _ = tag["fritt_sv_minne"]
    pcm = ljud_ur(mov, start, sek)
    m = am.Motor(str(am.PRIV / "robin_v5.jpg"))
    assert m.stil, "gammal stil (private/trana/lora.pt) laddades inte"
    gammal = rendera(m, pcm)
    ny = torch.load(lt.UT / "lora.pt", map_location="cpu", weights_only=False)
    fel = m.G.flow_transformer.load_state_dict({k: v.cuda() for k, v in ny["sd"].items()}, strict=False)
    assert not fel.unexpected_keys
    print(f"ny stil: steg {ny['steg']}, kontroll {ny['kontroll']:.4f} mot {ny['fore']:.4f} utan stil", flush=True)
    nya = rendera(m, pcm)
    n = min(len(gammal), len(nya))
    rikt = riktiga(mov, start, sek, n)
    rad = lambda f: cv2.resize(f, (int(f.shape[1] * H / f.shape[0]) // 2 * 2, H))
    ut = am.PRIV.parent.parent / "private" / "demo"
    ut.mkdir(parents=True, exist_ok=True)
    wav = lt.UT / "_jamfor.wav"
    x = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    sf.write(str(wav), resample_poly(x, 16000, 24000).astype(np.float32), 16000)
    odampad = "_odampad" if m.gest_av else ""  # AF_GEST_AV=1: utan motorns gester, blinkspärr och dämpning
    fil = ut / f"llf_stil_jamforelse{'' if lt.UT.name == 'trana_llf' else '_' + lt.UT.name.replace('trana_llf_', '')}{odampad}.mp4"
    bilder = [np.hstack([text(rad(rikt[i]), "riktig"), text(rad(gammal[i]), "gammal stil"), text(rad(nya[i]), "ny stil (LLF)")])
              for i in range(n)]
    hh, ww = bilder[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ww}x{hh}", "-r", "25",
                          "-i", "pipe:0", "-i", str(wav), "-c:a", "aac", "-shortest", "-c:v", "libx264", "-crf", "20",
                          "-pix_fmt", "yuv420p", str(fil)], stdin=subprocess.PIPE)
    for b in bilder:
        p.stdin.write(b.tobytes())
    p.stdin.close()
    p.wait()
    print(f"sparat {fil} ({n} bilder)", flush=True)
