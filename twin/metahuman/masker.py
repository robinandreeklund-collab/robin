"""Masker för fotogrammetrin: bara huvudet (hår + ansikte) syns, allt annat (bakgrund, kropp, kläder) är svart.

Kameran står still och huvudet vrids; utan masker skulle den stillastående bakgrunden och kroppen få
fotogrammetrin att tro att kameran inte rörde sig. MediaPipe selfie multiclass (klasser: 0 bakgrund, 1 hår,
2 kroppshud, 3 ansiktshud, 4 kläder, 5 övrigt). Sparar <bild>.mask.png bredvid varje bild (RealityScans namnform)
och en förhandsvisning.

  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\masker.py
"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
MODEL = str(HERE.parent / "gaussian" / "selfie_multiclass.tflite")
DIR = HERE.parent / "private" / "metahuman" / "bilder"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODEL), output_category_mask=True))
    imgs = sorted(p for p in DIR.glob("robin_*.jpg"))
    previews = []
    for p in imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        # huvudområdet i halv upplösning räcker för segmenteringen
        small = cv2.resize(img, (w // 2, h // 2))
        r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        cat = r.category_mask.numpy_view()
        m = np.isin(cat, [1, 3]).astype(np.uint8) * 255
        # största sammanhängande området (huvudet), fyll hål (ögon, mun), mjuka kanter bort
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (lab == big).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = cv2.drawContours(np.zeros_like(m), cnts, -1, 255, -1)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(p.with_suffix(".mask.png")), m)
        if len(previews) < 8 and int(p.stem[-3:]) % 9 == 0:
            vis = img.copy()
            vis[m == 0] = (vis[m == 0] * 0.25).astype(np.uint8)
            previews.append(cv2.resize(vis[:2400], (300, 333)))
    cv2.imwrite(str(DIR.parent / "masker_forhandsvisning.jpg"), np.hstack(previews))
    print(f"klart: {len(imgs)} masker -> {DIR}")


if __name__ == "__main__":
    main()
