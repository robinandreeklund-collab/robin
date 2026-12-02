"""Provar gesterna och blinkspärren: samma tal med och utan gester (och utan spärr), mätt med MediaPipe.

  - per gest: hur mycket målmåttet ändrades i gestens fönster jämfört med samma bilder utan gest
  - ögon: andel bilder med slutna ögon och längsta blundning, med och utan spärr
  - private/gester_ark.jpg: varje gest vid sin topp, bredvid samma bild utan gest
  - private/gester.mp4: videon med gester

  .venv\\Scripts\\python.exe prova_gester.py
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import af_motor as am
import riktningar as rk

HERE = Path(__file__).resolve().parent
LJUD = HERE.parent / "private" / "eval" / "ljud"
MAL = {"nicka": "pitch", "skaka_huvudet": "yaw", "titta_hoger": "yaw", "titta_vanster": "yaw", "titta_upp": "pitch",
       "luta_huvudet": "roll", "le": "le", "skratta": "le", "fundera": "bryn_ner", "forvanad": "bryn_upp",
       "chockad": "kak", "ledsen": "pitch", "skeptisk": "bryn_ner", "hoja_ogonbrynen": "bryn_upp",
       "blinka": "blink_h", "sucka": "blink_v", "missnojd": "bryn_ner"}


def kor(m, pcm, gester, sparr=True):
    m._sluten = 0
    m.gest_av = not sparr and not gester
    torch.manual_seed(7)
    s = am.Session(m, 300)
    f = []
    plan = sorted(gester)
    for i in range(0, len(pcm), 9600):
        while plan and plan[0][0] <= s.k:
            s.gester.append((plan[0][0], m.gest_kurvor(plan[0][1])))
            plan.pop(0)
        s.lagg_ljud(pcm[i:i + 9600])
        f += s.step(False)
    f += s.step(True)
    t, _ = s.avsluta()
    return f + t


def ogon(Y, keep):
    b = np.maximum(Y[:, rk.MATT.index("blink_v")], Y[:, rk.MATT.index("blink_h")])
    st = b > am.BLINK_STANGD
    run, langst = 0, 0
    for v in st:
        run = run + 1 if v else 0
        langst = max(langst, run)
    return st.mean() * 100, langst


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    x = np.concatenate([sf.read(str(LJUD / f"{n}.wav"), dtype="float32")[0] for n in ["06_lang", "10_jobb", "03_glad", "05_fraga", "08_skratt", "01_hej", "04_lugn", "09_bestamd", "02_pbm", "07_vokaler"]])
    sr = sf.info(str(LJUD / "06_lang.wav")).samplerate
    x = x if x.ndim == 1 else x.mean(1)
    pcm = (resample_poly(x, 24000, sr) * 32767).clip(-32768, 32767).astype("<i2").tobytes()
    m = am.Motor(str(HERE / "private" / "robin_v4.jpg"))
    namn = list(am.GESTER_AF)
    gester = [(30 + 62 * i, g) for i, g in enumerate(namn)]
    with torch.no_grad(), m._ac():
        utan = kor(m, pcm, [], sparr=False)
        sparr = kor(m, pcm, [], sparr=True)
        med = kor(m, pcm, gester, sparr=True)
    n = min(len(utan), len(med), len(sparr))
    lm = rk.matare()
    Yu, ku = rk.mat(lm, utan[:n])
    lm = rk.matare()
    Ys, ks = rk.mat(lm, sparr[:n])
    lm = rk.matare()
    Ym, km = rk.mat(lm, med[:n])
    print(f"ögon utan spärr: slutna {ogon(Yu, ku)[0]:.1f} %, längsta {ogon(Yu, ku)[1]} bilder")
    print(f"ögon med spärr:  slutna {ogon(Ys, ks)[0]:.1f} %, längsta {ogon(Ys, ks)[1]} bilder")
    iu = {k: i for i, k in enumerate(ks)}
    rader = []
    for s0, g in gester:
        L = len(m.gest_kurvor(g))
        if s0 + L > n:
            continue
        k = rk.MATT.index(MAL[g])
        c = m.gest_kurvor(g)[:, am.STYR.index(MAL[g])]
        topp = s0 + int(np.argmax(np.abs(c)))
        idx = [j for j in range(s0, s0 + L) if j in iu and j in km]
        if not idx:
            continue
        mm = {kk: i for i, kk in enumerate(km)}
        d = np.array([Ym[mm[j], k] - Ys[iu[j], k] for j in idx])
        onskat = c[[j - s0 for j in idx]]
        if MAL[g] in ("nicka", "skaka_huvudet") or g in ("nicka", "skaka_huvudet"):
            fick = np.corrcoef(d, onskat)[0, 1]
            print(f"{g:16s} {MAL[g]:9s} önskat ±{np.abs(onskat).max():.2f}  fick spann {np.ptp(d):.2f}  följer kurvan r={fick:.2f}")
        else:
            print(f"{g:16s} {MAL[g]:9s} önskat {onskat[np.argmax(np.abs(onskat))]:+.2f}  fick {d[np.argmax(np.abs(onskat))]:+.2f}")
        a = cv2.resize(sparr[topp], (220, 220))
        b = cv2.resize(med[topp], (220, 220))
        cv2.putText(b, g, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        rader.append(np.hstack([a, b]))
    while len(rader) % 3:
        rader.append(np.zeros_like(rader[0]))
    ark = np.vstack([np.hstack(rader[i:i + 3]) for i in range(0, len(rader), 3)])
    cv2.imwrite(str(HERE / "private" / "gester_ark.jpg"), ark)
    h, w = med[0].shape[:2]
    wav = HERE / "private" / "gester.wav"
    sf.write(str(wav), np.frombuffer(pcm, "<i2"), 24000)
    pr = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25",
                           "-i", "pipe:0", "-i", str(wav), "-c:a", "aac", "-c:v", "libx264", "-crf", "18", "-pix_fmt",
                           "yuv420p", str(HERE / "private" / "gester.mp4")], stdin=subprocess.PIPE)
    for i, f in enumerate(med):
        f = f.copy()
        akt = [g for s0, g in gester if s0 <= i < s0 + len(m.gest_kurvor(g))]
        if akt:
            cv2.putText(f, akt[0], (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        pr.stdin.write(f.tobytes())
    pr.stdin.close()
    pr.wait()
    print("klart")


if __name__ == "__main__":
    main()
