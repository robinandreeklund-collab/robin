"""Mätklippen (twin/private/eval/ljud/*.wav) genom den strömmande servern (/stream, bitar om 0,2 s som appen),
sparade som video med ljud i twin/private/eval/<mapp>/ så att twin/eval/mat.py kan mäta dem.

  .venv\\Scripts\\python.exe eval_strom.py [mapp=af_strom] [url=http://127.0.0.1:8794]
"""
import json
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

EVAL = Path(__file__).resolve().parent.parent / "private" / "eval"


def main():
    mapp = sys.argv[1] if sys.argv[1:] else "af_strom"
    U = sys.argv[2] if sys.argv[2:] else "http://127.0.0.1:8794"
    X = ("&" + sys.argv[3]) if sys.argv[3:] else ""  # t.ex. w=600&q=82 (mötets storlek)
    ut = EVAL / mapp
    ut.mkdir(exist_ok=True)
    for wav in sorted((EVAL / "ljud").glob("*.wav")):
        x, sr = sf.read(str(wav), dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        p = (resample_poly(x, 24000, sr) * 32767).clip(-32768, 32767).astype("<i2").tobytes()
        sid, fr = f"e{time.time()}", []
        for i in range(0, len(p) + 1, 9600):
            fin = i + 9600 >= len(p)
            b = urllib.request.urlopen(urllib.request.Request(
                f"{U}/stream?sid={sid}&state=%7B%22c%22%3A300%7D&final={int(fin)}{X}", data=p[i:i + 9600], method="POST"),
                timeout=60).read()
            n, o = struct.unpack_from("<I", b)[0], 4
            for _ in range(n):
                L = struct.unpack_from("<I", b, o)[0]
                fr.append(cv2.imdecode(np.frombuffer(b[o + 4:o + 4 + L], np.uint8), 1))
                o += 4 + L
            if fin:
                break
        h, w = fr[0].shape[:2]
        pr = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                               "-r", "25", "-i", "pipe:0", "-i", str(wav), "-c:a", "aac", "-c:v", "libx264", "-crf", "16",
                               "-pix_fmt", "yuv420p", str(ut / f"{wav.stem}.mp4")], stdin=subprocess.PIPE)
        for f in fr:
            pr.stdin.write(f.tobytes())
        pr.stdin.close()
        pr.wait()
        print(wav.stem, len(fr), flush=True)


if __name__ == "__main__":
    main()
