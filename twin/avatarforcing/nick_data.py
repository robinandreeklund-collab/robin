"""Riktiga nickar: Robins rörelse när han lyssnar och nickar, ur inspelningsstationens tagningar (lyssna_nicka_*,
twin/private/livelinkface/, lokalt, aldrig i git).

Robin 2026-12-07 (om del 4-videon): "våran modell gör ju ingen nick, utan är mer som någon tic. Kollar du på min
riktiga bild är det en riktig nick." Mätt (ARKit HeadPitch, 60 bilder/s): hans lyssnarnickar är 2,7° i median (p90
5-6°), går snabbt ner (0,2-0,3 s) och långsammare upp (0,4-0,5 s), ofta 1-2 i följd, med 1-4 s mellanrum. Tvillingen
när den lyssnar: huvudet rör sig en fjärdedel så mycket (LUGN 0,35 dämpar modellens vinklar) och nick_liten är en
symmetrisk dipp på 0,6 s.

Här kodas hela tagningarna med rörelsekodaren (samma utsnitt och kod som llf_trana.data_hel, så koderna betyder
samma sak som när motorn ritar robin_v5), och nickarna klipps ut med telefonens HeadPitch som facit: en nick eller
en följd av nickar, plus lite före och efter. Motorn spelar dem som repriser (af_motor.Session.lagg_repris) när
tvillingen lyssnar (AF_LYSSNA_NICK).

  twin/avatarforcing/.venv/Scripts/python.exe twin/avatarforcing/nick_data.py
Skriver twin/avatarforcing/private/nick/nick.npz (gitignorerat) och en lista över klippen.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AF = Path(os.environ.get("AF_DIR", r"C:\Users\robin\Documents\robin\twin\avatarforcing"))
LLF = AF.parent / "private" / "livelinkface" / "2026-12-07"
UT = AF / "private" / "nick"
# bara varv 2 (_02): i varv 1 satt ansiktet för nära och utsnittet klipptes mot kanten (fel storlek mot v5)
TAGNINGAR = ["lyssna_nicka_1_02", "lyssna_nicka_2_02"]
FPS = 25


def arkit(take):
    import pandas as pd
    from scipy.signal import savgol_filter
    d = pd.read_csv(glob.glob(str(LLF / take / "*_iPhone.csv"))[0])
    p = savgol_filter(np.degrees(d["HeadPitch"].to_numpy(float)), 9, 2)
    jaw = d["JawOpen"].to_numpy(float)
    # blicken: åt sidan (ut minus in, båda ögonen) och upp/ned, som avvikelse från hans vanliga (in i kameran)
    gh = ((d.EyeLookOutLeft - d.EyeLookInLeft + d.EyeLookInRight - d.EyeLookOutRight) / 2).to_numpy(float)
    gv = ((d.EyeLookUpLeft + d.EyeLookUpRight - d.EyeLookDownLeft - d.EyeLookDownRight) / 2).to_numpy(float)
    blick = np.maximum(np.abs(gh - np.median(gh)) / 0.3, np.abs(gv - np.median(gv)) / 0.45)  # > 1: tittar bort
    t = np.arange(len(p)) / 60.0
    tt = np.arange(0, t[-1], 1 / FPS)  # till 25 bilder/s
    return np.interp(tt, t, p), np.interp(tt, t, jaw), np.interp(tt, t, blick)


def nickar(p, jaw):
    """[(start, slut)] i bilder: en nick eller en följd av nickar (inom 0,9 s), med 0,3 s före och 0,4 s efter."""
    import pandas as pd
    from scipy.signal import find_peaks
    trend = pd.Series(p).rolling(FPS * 2, center=True, min_periods=1).median().to_numpy()
    hp = p - trend
    ev = []
    for sgn in (1, -1):
        pk, pr = find_peaks(sgn * hp, prominence=1.5, distance=int(0.25 * FPS))
        for i, k in enumerate(pk):
            ev.append((pr["left_bases"][i], k, pr["right_bases"][i], pr["prominences"][i]))
    ev.sort(key=lambda e: e[1])
    ut, cur = [], None
    for a, k, b, pm in ev:
        s, e = max(a, k - int(0.5 * FPS)), min(b, k + int(0.7 * FPS))
        if cur and s - cur[1] < int(0.9 * FPS):
            cur = [cur[0], max(cur[1], e), max(cur[2], pm)]
        else:
            if cur:
                ut.append(cur)
            cur = [s, e, pm]
    if cur:
        ut.append(cur)
    klipp = []
    for s, e, pm in ut:
        s, e = max(0, s - int(0.3 * FPS)), min(len(p), e + int(0.4 * FPS))
        if not (0.8 * FPS <= e - s <= 4.0 * FPS):
            continue
        if np.percentile(jaw[s:e], 90) > 0.25:  # pratar (inte ett "mm"): munnen ska vara lyssnarens
            continue
        klipp.append((int(s), int(e), float(pm)))
    return klipp


def stycken(p, jaw, blick):
    """Hela lyssnandet i stycken om 2-5 s, skurna där huvudet är stilla och nära sin hållning (så att bytet till och
    från modellens rörelse inte syns). -> [(start, slut, nickar i stycket, största nick i grader)]"""
    import pandas as pd
    from scipy.signal import find_peaks
    n = len(p)
    trend = pd.Series(p).rolling(FPS * 2, center=True, min_periods=1).median().to_numpy()
    hp = p - trend
    fart = np.convolve(np.abs(np.gradient(p)), np.ones(5) / 5, "same")
    kost = fart / (np.median(fart) + 1e-6) + np.abs(hp) / 0.7
    pk, pr = find_peaks(np.abs(hp), prominence=1.5, distance=int(0.25 * FPS))
    ut, a = [], FPS  # första sekunden: han kommer till ro efter nedräkningen
    while a + 2 * FPS < n - FPS // 2:
        lo, hi = a + 2 * FPS, min(n - FPS // 2, a + 5 * FPS)
        b = lo + int(np.argmin(kost[lo:hi]))
        i = (pk >= a) & (pk < b)
        # pratar han hoppas stycket över ("mm" får vara med), och likaså om han tittar bort (på skärmen): tvillingen
        # ska se på den den lyssnar på (förra provet: halva styckena hade blicken åt sidan, ögonkontakten räckte inte)
        if np.percentile(jaw[a:b], 90) <= 0.3 and np.percentile(blick[a:b], 95) <= 1.0:
            ut.append((a, b, int(i.sum()), float(pr["prominences"][i].max()) if i.any() else 0.0))
        a = b
    return ut


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(AF))
    import llf_trana as lt
    ut = {}
    for take in TAGNINGAR:
        info = json.loads((LLF / take / "info.json").read_text("utf-8"))
        ut[take] = (LLF / take / f"{info['slate']}_{info['take']}_iPhone.mov", 0.0, info["take"])
    lt.TAL = {t: t for t in TAGNINGAR}
    lt.senaste_tagningar = lambda dag: ut
    lt.UT = UT
    UT.mkdir(parents=True, exist_ok=True)
    if not (UT / "koder.npz").exists() or any(t + "_rd" not in np.load(UT / "koder.npz").files for t in TAGNINGAR):
        lt.data_hel(LLF, "koder.npz")
    kod = np.load(UT / "koder.npz")
    rep, lista = {}, []
    for take in TAGNINGAR:
        rd = kod[take + "_rd"].astype(np.float32)
        p, jaw, blick = arkit(take)
        for s, e, nn, pm in stycken(p[:len(rd)], jaw[:len(rd)], blick[:len(rd)]):
            namn = f"lyssna_{len(rep):02d}"
            rep[namn] = rd[s:e]
            lista.append({"namn": namn, "tagning": take, "start_s": round(s / FPS, 2), "sek": round((e - s) / FPS, 2),
                          "nickar": nn, "storsta_grader": round(pm, 1)})
            print(lista[-1], flush=True)
    np.savez(UT / "nick.npz", **rep)
    (UT / "nick.json").write_text(json.dumps(lista, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rep)} lyssnarstycken -> {UT / 'nick.npz'}", flush=True)


if __name__ == "__main__":
    main()
