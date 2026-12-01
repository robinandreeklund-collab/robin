"""Sätter ihop ansiktets färgtextur: Robins projicerade hud (projicera_hud.py) där skanningen täcker, och utfyllnad
där den inte gör det (hjässan under håret, nacken, insidan av läpparna): inpainting från kanterna i låg upplösning
ovanpå hudens medelton, mjuk övergång. Resultat: bake/robin_bc.png (4096, sRGB) för ue_hud.py --satt.

  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\hud_komposit.py
"""
from pathlib import Path

import cv2
import numpy as np

B = Path(__file__).resolve().parent.parent / "private" / "metahuman" / "bake"


def main():
    bc = cv2.imread(str(B / "skanning_bc.png"))
    m = cv2.imread(str(B / "skanning_mask.png"), 0)
    # små hål (mellan texlar) stängs, kanten krymps lite (skanningens kanter är sämst)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    hud = np.median(bc[m > 0].reshape(-1, 3), axis=0)
    print("hudens medianton (BGR)", hud)
    # utfyllnad: inpainting i 512 px, uppskalad
    s = 512
    small = cv2.resize(bc, (s, s), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(m, (s, s), interpolation=cv2.INTER_AREA)
    small[sm < 128] = hud
    fill = cv2.inpaint(small, (sm < 128).astype(np.uint8) * 255, 12, cv2.INPAINT_TELEA)
    fill = cv2.GaussianBlur(fill, (0, 0), 3)
    fill = cv2.resize(fill, (bc.shape[1], bc.shape[0]), interpolation=cv2.INTER_CUBIC)
    # mörka fläckar (näsborrarnas och munnens skuggor från skanningen) fylls från omgivande hud
    gra = cv2.cvtColor(bc, cv2.COLOR_BGR2GRAY)
    H, W = gra.shape
    ruta = np.zeros_like(gra, bool)
    ruta[int(0.44 * H):int(0.55 * H), int(0.42 * W):int(0.58 * W)] = True  # näsborrarna i MetaHumans UV
    mork = ((gra < 95) & (m > 0) & ruta).astype(np.uint8)
    mork = cv2.dilate(mork, np.ones((15, 15), np.uint8)) * 255
    print("mörka texlar:", int((mork > 0).sum()))
    h2 = 1024
    bs = cv2.resize(bc, (h2, h2), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mork, (h2, h2), interpolation=cv2.INTER_NEAREST)
    fyllt = cv2.resize(cv2.inpaint(bs, ms, 9, cv2.INPAINT_TELEA), bc.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
    am = cv2.GaussianBlur(mork.astype(np.float32) / 255, (0, 0), 4)[..., None]
    bc = (bc * (1 - am) + fyllt * am).astype(np.uint8)
    a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 6)[..., None]
    ut = (bc * a + fill * (1 - a)).astype(np.uint8)
    cv2.imwrite(str(B / "robin_bc.png"), ut)
    cv2.imwrite(str(B / "robin_bc_liten.jpg"), cv2.resize(ut, (700, 700)))
    print("KLART")


if __name__ == "__main__":
    main()
