"""Gör AVTR-1:s indata av det fyrkantiga porträttet: avataren måste vara liggande 1920x1080 (annars sträcks den).

  robin_169.png  porträttet (1080x1080) i mitten, sidorna fyllda med kantens färg rad för rad (väggen fortsätter)
  rum_169.png    bara väggen: varje rad är en övergång mellan vänster- och högerkantens färg, utan Robin
                 (bakgrunden bakom matteringen; Robins eget rum utan dubbelkonturer när huvudet rör sig)

  brain\\.venv\\Scripts\\python.exe twin\\eval\\avtr1_portratt.py [--bakgrund portratt]

--bakgrund portratt: bakgrunden blir porträttet självt (för rum som inte är en slät vägg; huvudet rör sig så lite
att den gamla konturen nästan aldrig syns).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

EVAL = Path(__file__).resolve().parent.parent / "private" / "eval"


def main():
    sq = cv2.resize(cv2.imread(str(EVAL / "portratt.png")), (1080, 1080), interpolation=cv2.INTER_AREA)
    left = sq[:, :12].mean(1)          # (1080, 3)
    right = sq[:, -12:].mean(1)
    t = np.linspace(0, 1, 1920)[None, :, None]
    rum = (left[:, None, :] * (1 - t) + right[:, None, :] * t).astype(np.uint8)
    img = np.empty((1080, 1920, 3), np.uint8)
    img[:, :420] = left[:, None, :]
    img[:, 1500:] = right[:, None, :]
    img[:, 420:1500] = sq
    cv2.imwrite(str(EVAL / "robin_169.png"), img)
    cv2.imwrite(str(EVAL / "rum_169.png"), img if "portratt" in sys.argv else rum)
    print("klart:", EVAL / "robin_169.png", EVAL / "rum_169.png")


if __name__ == "__main__":
    main()
