"""Renderar avatarprovets tio meningar med Ditto (porträttanimering, LivePortrait-familjen) från studiobilden
-> twin/private/eval/ditto/<klipp>.mp4, så att twin/eval/mat.py kan jämföra med MuseTalk v3/v4.

  .venv\\Scripts\\python.exe rendera_prov.py [källbild]
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "ditto-talkinghead"
EVAL = HERE.parent / "private" / "eval"
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from inference import run  # noqa: E402
from stream_pipeline_offline import StreamSDK  # noqa: E402


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "private" / "robin_studio.png")
    out = EVAL / "ditto"
    out.mkdir(parents=True, exist_ok=True)
    sdk = StreamSDK("./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "./checkpoints/ditto_pytorch")
    for wav in sorted((EVAL / "ljud").glob("*.wav")):
        t0 = time.time()
        run(sdk, str(wav), src, str(out / f"{wav.stem}.mp4"))
        print(f"KLAR {wav.stem}: {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
