"""Anpassa stabiliseringen (ansiktets mitt och bredd ur rörelsens 20 riktningar) på både tomgång och tal, så att
den gäller hela rörelseomfånget (anpassad bara på tomgången, eller med en trasig modell, räknade den fel i tal och
zoomade/flyttade i stället för att stabilisera). Skriver private/stabil_<bild>.npy som af_motor läser.

  .venv\\Scripts\\python.exe stabil_fit.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import af_motor as am

HERE = Path(__file__).resolve().parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    bild = Path(sys.argv[1]) if sys.argv[1:] else HERE / "private" / "robin_v4.jpg"
    m = am.Motor(str(bild))
    m.stabil = None
    lats, frames = [m.idle_lat / am.TOMGANG_DAMP], []  # tomgången odämpad (större omfång)
    with torch.no_grad(), m._ac():
        L = lats[0]
        for i in range(0, am.TOMGANG, am.BLOCK):
            frames += m.decode(L[:, i:i + am.BLOCK])
        for namn in ["03_glad", "06_lang", "08_skratt", "10_jobb"]:
            x, sr = sf.read(str(HERE.parent / "private" / "eval" / "ljud" / f"{namn}.wav"), dtype="float32")
            x16 = resample_poly(x if x.ndim == 1 else x.mean(1), 24000, sr)
            pcm = (x16 * 32767).clip(-32768, 32767).astype("<i2").tobytes()
            s = am.Session(m, 0)
            s.c = 0
            got, lat = [], []
            orig = m.decode

            def spara(l, *args, o=orig):  # fånga latenterna som avkodas
                lat.append(l.detach().clone())
                return o(l, *args)
            m.decode = spara
            for i in range(0, len(pcm), 9600):
                s.lagg_ljud(pcm[i:i + 9600])
                got += s.step(False)
            got += s.step(True)
            m.decode = orig
            lats.append(torch.cat(lat, 1)[:, :len(got)])
            frames += got
    allt = torch.cat(lats, 1)
    B = m.stabil_fit(frames, allt)
    fil = HERE / "private" / f"stabil_{hashlib.md5(open(bild, 'rb').read()).hexdigest()[:10]}_p{am.PAD}u{am.UPP}{'h2' if am.HEL else ''}.npy"
    np.save(fil, B)
    print("sparat", fil.name, len(frames), "bilder")


if __name__ == "__main__":
    main()
