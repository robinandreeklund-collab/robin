"""Projicerar skanningens hudfärg till MetaHuman-huvudets UV (ersätter Cycles-bakningen, som tappade mitten av
ansiktet). För varje texel inne i en UV-triangel: 3D-punkt via barycentriska koordinater -> närmaste punkt på
skanningen (KD-träd över tätt samplade punkter med egna UV) -> färg ur RealityScans textur. Texlar längre än
MAXD från skanningen blir otäckta (mask 0).

  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\projicera_hud.py
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

D = Path(__file__).resolve().parent.parent / "private" / "metahuman"
B = D / "bake"
RES = 4096
MAXD = 0.012  # m
TATHET = 6  # samplingar per triangelkant


def main():
    n = np.load(B / "nat.npz")
    mv, mt, muv, sv, st, suv = (n[k] for k in ("mv", "mt", "muv", "sv", "st", "suv"))
    tex = cv2.imread(str(D / "huvud_u1_v1_diffuse.png"))
    th, tw = tex.shape[:2]
    # täta samplingar på skanningen: barycentriskt rutnät per triangel
    k = TATHET
    ab = np.array([(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)])
    w = np.c_[1 - ab.sum(1), ab]  # (m, 3)
    P = np.einsum("mk,tkd->tmd", w, sv[st]).reshape(-1, 3)
    U = np.einsum("mk,tkd->tmd", w, suv).reshape(-1, 2)
    print(f"skanning: {len(P) / 1e6:.1f} M samplingar", flush=True)
    kd = cKDTree(P)
    # rastrera MetaHuman-trianglarna i UV
    out = np.zeros((RES, RES, 3), np.uint8)
    mask = np.zeros((RES, RES), np.uint8)
    pts_all, pix_all = [], []
    for t in range(len(mt)):
        uvt = muv[t] * [RES, -RES] + [0, RES]  # v uppåt -> rad nedåt
        x0, y0 = np.floor(uvt.min(0)).astype(int)
        x1, y1 = np.ceil(uvt.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, RES - 1), min(y1, RES - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        p = np.c_[xs.ravel(), ys.ravel()]
        a, b, c = uvt
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (p[:, 0] - c[0]) + (c[0] - b[0]) * (p[:, 1] - c[1])) / den
        l2 = ((c[1] - a[1]) * (p[:, 0] - c[0]) + (a[0] - c[0]) * (p[:, 1] - c[1])) / den
        l3 = 1 - l1 - l2
        inne = (l1 >= -0.01) & (l2 >= -0.01) & (l3 >= -0.01)
        if not inne.any():
            continue
        L = np.c_[l1, l2, l3][inne]
        pts_all.append(L @ mv[mt[t]])
        pix_all.append(p[inne].astype(int))
    pts = np.concatenate(pts_all)
    pix = np.concatenate(pix_all)
    print(f"texlar: {len(pts) / 1e6:.1f} M", flush=True)
    d, i = kd.query(pts, workers=-1)
    ok = d < MAXD
    uv = U[i[ok]]
    tx = np.clip((uv[:, 0] % 1) * tw, 0, tw - 1).astype(int)
    ty = np.clip((1 - uv[:, 1] % 1) * th, 0, th - 1).astype(int)
    px = pix[ok]
    out[px[:, 1], px[:, 0]] = tex[ty, tx]
    mask[px[:, 1], px[:, 0]] = 255
    cv2.imwrite(str(B / "skanning_bc.png"), out)
    cv2.imwrite(str(B / "skanning_mask.png"), mask)
    print(f"KLART: täckt {ok.mean() * 100:.0f} % av huvudets texlar", flush=True)


if __name__ == "__main__":
    main()
