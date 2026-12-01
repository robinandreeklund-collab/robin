"""Demo: ett längre provklipp med gester och miner som rörelsekurvor (rorelser.py), för att kontrollera riktningar
och att allt ser naturligt ut. -> private/demo_gester.mp4 + kontaktark.

  .venv\\Scripts\\python.exe demo_gester.py
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "ditto-talkinghead"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
os.chdir(REPO)
from inference import run  # noqa: E402
from stream_pipeline_offline import StreamSDK  # noqa: E402

import rorelser  # noqa: E402

SEK = 25
PLAN = [("le", 5), ("nicka", 60), ("titta_hoger", 110), ("titta_vanster", 170), ("forvanad", 230),
        ("skaka_huvudet", 270), ("fundera", 330), ("luta_huvudet", 380)]


def main():
    wav = HERE.parent / "private" / "eval" / "ljud" / "06_lang.wav"
    lang = HERE / "private" / "demo_ljud.wav"
    # ljudet + tystnad, så att gesterna syns även när han inte pratar (ca 18 s)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af", "apad=whole_dur=18", "-ar", "16000",
                    str(lang)], check=True)
    sdk = StreamSDK("./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "./checkpoints/ditto_pytorch")
    ctrl = rorelser.kurvor(18 * SEK, PLAN)
    out = HERE / "private" / "demo_gester.mp4"
    run(sdk, str(lang), str(HERE / "private" / "robin_studio.png"), str(out), {"run_kwargs": {"ctrl_info": ctrl}})
    picks = [s + rorelser.langd(n) // 2 for n, s in PLAN]
    sel = "+".join(f"eq(n\\,{p})" for p in [0] + picks)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-vf", f"select='{sel}',scale=240:-1,tile=9x1",
                    "-frames:v", "1", str(HERE / "private" / "demo_gester_ark.jpg")], check=True)
    print("plan:", [(n, s + rorelser.langd(n) // 2) for n, s in PLAN])


if __name__ == "__main__":
    main()
