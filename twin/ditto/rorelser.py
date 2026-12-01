"""Gester och miner som rörelsekurvor för Ditto (ctrl_info per bildruta): ingen videoklippsväxling, utan mjuka
förskjutningar av huvudets vinklar (grader) och ansiktsuttrycket (Dittos 63 uttrycksparametrar) ovanpå rörelserna som
talet ger. Allt kan överlappa: le medan han pratar, nicka medan han ler.

  kurvor(n, [("le", 10), ("nicka", 40)])  -> {bild: {"delta_pitch": .., "delta_exp": array}}

Minerna är uppmätta ur Robins uttrycksklipp (uttryck.py -> private/uttryck.npz).
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FPS = 25
_U = None


def uttryck():
    global _U
    if _U is None:
        f = HERE / "private" / "uttryck.npz"
        _U = dict(np.load(f)) if f.exists() else {}
    return _U


def _hold(n, upp=0.3, topp=1.2, ner=0.5):
    """Mjuk kuvert: upp, håll, ner (sekunder) -> array 0..1 med n_tot bilder."""
    a, b, c = int(upp * FPS), int(topp * FPS), int(ner * FPS)
    s = lambda k: 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, max(k, 1)))
    return np.concatenate([s(a), np.ones(b), s(c)[::-1]])


def _sin(sek, cykler, amp):
    t = np.linspace(0, 1, int(sek * FPS))
    env = np.sin(np.pi * t) ** 0.7
    return amp * env * np.sin(2 * np.pi * cykler * t)


# Huvudrörelser: (kanal, kurva). Tecken kontrollerade i bild (Dittos yaw: negativt = Robins höger).
def _huvud(namn):
    if namn == "nicka":
        return {"delta_pitch": _sin(1.6, 2, 7.0)}
    if namn == "skaka_huvudet":
        return {"delta_yaw": _sin(1.8, 2, 11.0)}
    if namn == "titta_hoger":
        return {"delta_yaw": -24.0 * _hold(0.45, 1.0, 0.55)}
    if namn == "titta_vanster":
        return {"delta_yaw": 24.0 * _hold(0.45, 1.0, 0.55)}
    if namn == "titta_upp":
        return {"delta_pitch": -12.0 * _hold(0.4, 1.0, 0.5)}
    if namn == "luta_huvudet":
        return {"delta_roll": 9.0 * _hold(0.5, 1.4, 0.6)}
    return {}


MINER = {  # namn -> (styrka, kuvert)
    "le": (1.0, (0.35, 1.8, 0.7)), "skratta": (1.0, (0.25, 1.6, 0.8)), "fundera": (1.0, (0.5, 1.6, 0.6)),
    "forvanad": (1.0, (0.2, 1.0, 0.6)), "chockad": (1.0, (0.15, 1.0, 0.7)), "ledsen": (1.0, (0.6, 1.8, 0.8)),
    "skeptisk": (1.0, (0.4, 1.4, 0.6)), "hoja_ogonbrynen": (1.0, (0.25, 0.9, 0.5)), "blinka": (1.0, (0.12, 0.25, 0.2)),
    "sucka": (1.0, (0.5, 1.0, 0.8)), "missnojd": (1.0, (0.5, 1.4, 0.6)), "titta_upp": (0.8, (0.4, 1.0, 0.5)),
}
GESTER = sorted(set(MINER) | {"nicka", "skaka_huvudet", "titta_hoger", "titta_vanster", "luta_huvudet"})


def langd(namn) -> int:
    """Hur många bilder gesten tar (för tidslinjen)."""
    n = max((len(v) for v in _huvud(namn).values()), default=0)
    if namn in MINER:
        n = max(n, len(_hold(*MINER[namn][1])))
    return n


def kurvor(n_bilder: int, gester: list[tuple[str, int]], start: int = 0) -> dict:
    """gester: [(namn, startbild)] i absoluta bildnummer; returnerar ctrl_info för bilderna start..start+n."""
    pose = {k: np.zeros(n_bilder, np.float32) for k in ("delta_pitch", "delta_yaw", "delta_roll")}
    exp = np.zeros((n_bilder, 63), np.float32)
    U = uttryck()
    for namn, s0 in gester:
        off = s0 - start
        for k, c in _huvud(namn).items():
            i0, i1 = max(off, 0), min(off + len(c), n_bilder)
            if i1 > i0:
                pose[k][i0:i1] += c[i0 - off:i1 - off]
        if namn in MINER and namn in U:
            styrka, kuv = MINER[namn]
            c = _hold(*kuv) * styrka
            i0, i1 = max(off, 0), min(off + len(c), n_bilder)
            if i1 > i0:
                exp[i0:i1] += c[i0 - off:i1 - off, None] * U[namn][None]
    out = {}
    for i in range(n_bilder):
        d = {k: float(v[i]) for k, v in pose.items() if abs(v[i]) > 1e-3}
        if np.abs(exp[i]).max() > 1e-5:
            d["delta_exp"] = exp[i][None]
        if d:
            out[start + i] = d
    return out
