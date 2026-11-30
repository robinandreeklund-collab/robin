"""Kör LivePortraits inference.py på Radeon (gfx1151) utan MIOpen.

MIOpens batchnorm ger miopenStatusUnknownError på gfx1151, så alla lager körs med PyTorchs egna kärnor.
Argumenten skickas vidare oförändrade, t.ex.:
  python run_liveportrait.py -s private/robin_1024.jpg -d LivePortrait/assets/examples/driving/d14.mp4 \
      -o private/lp --animation_region pose
"""
import os
import runpy
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVEPORTRAIT = HERE / "LivePortrait"


def main():
    # LivePortraits förloppsrad har emoji, som Windows-konsolens teckentabell inte klarar.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    import torch
    if torch.version.hip:  # bara AMD; på NVIDIA körs cuDNN som vanligt
        torch.backends.cudnn.enabled = False
    # Sökvägar i argumenten är relativa till twin/demo, men LivePortrait måste köras i sin egen mapp.
    args = [str((HERE / a).resolve()) if (HERE / a).exists() or a.startswith(("private", "work")) else a
            for a in sys.argv[1:]]
    os.chdir(LIVEPORTRAIT)
    sys.path.insert(0, str(LIVEPORTRAIT))
    sys.argv = ["inference.py"] + args
    code = 0
    try:
        runpy.run_path("inference.py", run_name="__main__")
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # processen kan annars hänga vid avslut efter GPU-arbete på Windows/ROCm


if __name__ == "__main__":
    main()
