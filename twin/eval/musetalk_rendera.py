"""Renderar avatarprovets meningar med MuseTalk (ansiktsservern på 8791 måste köra) -> twin/private/eval/musetalk/.
Mäter också tiden per klipp (hela klippet, inte första bilden).

  brain\\.venv\\Scripts\\python.exe twin\\eval\\musetalk_rendera.py
"""
import sys
import time
import urllib.request
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "private" / "eval"
OUT = EVAL / (sys.argv[1] if len(sys.argv) > 1 else "musetalk")  # t.ex. musetalk_v4 för en ny bank


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for wav in sorted((EVAL / "ljud").glob("*.wav")):
        f = OUT / f"{wav.stem}.mp4"
        if f.exists():
            continue
        t0 = time.time()
        req = urllib.request.Request("http://127.0.0.1:8791/render?state=0", data=wav.read_bytes(), method="POST",
                                     headers={"Content-Type": "audio/wav"})
        f.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        print(f"klar: {f.name} ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
