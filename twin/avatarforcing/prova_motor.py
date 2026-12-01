"""Prov av af_motor: tomgång, ett strömmat svar (ljud i bitar om 0,2 s) och hoppet in i/ut ur talet.

  .venv\\Scripts\\python.exe prova_motor.py [ljud.wav]
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import af_motor as am

HERE = Path(__file__).resolve().parent
PRIV = HERE / "private"


def spara(frames, ut, wav=None):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "pipe:0"]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(ut)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def main():
    wav = Path(sys.argv[1] if sys.argv[1:] else HERE.parent / "private" / "eval" / "ljud" / "06_lang.wav")
    t0 = time.time()
    m = am.Motor(str(PRIV / "robin_v4.jpg"))
    print(f"motor klar på {time.time() - t0:.0f} s, ruta {m.box}, bild {m.full.shape}")
    spara(m.idle_frames, PRIV / "af_tomgang.mp4")
    x, sr = sf.read(str(wav), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    pcm = (resample_poly(x, 24000, sr) * 32767).clip(-32768, 32767).astype("<i2").tobytes()
    c = 300
    s = am.Session(m, c)
    frames, tider = [], []
    bit = 24000 * 2 // 5  # 0,2 s
    for i in range(0, len(pcm), bit):
        s.lagg_ljud(pcm[i:i + bit])
        t1 = time.time()
        f = s.step(final=False)
        if f:
            tider.append((time.time() - t1) / len(f) * 1000)
        frames += f
    t1 = time.time()
    f = s.step(final=True)
    frames += f
    svans, resume = s.avsluta()
    frames += svans
    print(f"{len(frames)} talbilder, {np.mean(tider):.0f} ms/bild i medel (block om 10), sista {len(f)} på "
          f"{time.time() - t1:.2f} s; tillbaka till tomgångsbild {resume}")
    d_in = np.abs(frames[0].astype(int) - m.idle_frames[c].astype(int)).mean()
    d_ref = np.abs(m.idle_frames[c + 1].astype(int) - m.idle_frames[c].astype(int)).mean()
    d_ut = np.abs(frames[-1].astype(int) - m.idle_frames[resume].astype(int)).mean()
    print(f"hopp in: {d_in:.1f} (tomgång bild till bild: {d_ref:.1f}), hopp ut: {d_ut:.1f}")
    alla = m.idle_frames[c - 25:c + 1] + frames + m.idle_frames[resume:resume + 25]
    tyst = np.zeros(int(26 / 25 * 16000), np.float32)
    x16 = resample_poly(x, 16000, sr).astype(np.float32)
    sf.write(str(PRIV / "_af_ljud.wav"), np.concatenate([tyst, x16, np.zeros(16000, np.float32)]), 16000)
    spara(alla, PRIV / "af_strom.mp4", PRIV / "_af_ljud.wav")
    print("sparat private/af_strom.mp4 och af_tomgang.mp4")


if __name__ == "__main__":
    main()
