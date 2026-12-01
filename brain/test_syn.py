"""Provar tvillingens syn (kamerabilden i hjärnan), utan att spara något.

  brain\\.venv\\Scripts\\python.exe brain\\test_syn.py <bild.jpg> [fler bilder ...]
"""
import sys
import time
from pathlib import Path

from robin_brain.twin import Twin

FRAGOR = ["Vad håller jag upp med handen?", "Hur ser jag ut idag?", "Titta åt höger!", "Kan du nicka?",
          "Vad ska vi äta ikväll?"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    twin = Twin("robin", save=False)
    twin._history = lambda: []
    for img in sys.argv[1:]:
        print(f"\n===== {Path(img).name}")
        for q in FRAGOR:
            twin.camera = {"jpg": Path(img).read_bytes(), "t": time.time()}
            t0 = time.time()
            tools = []
            ans = "".join(twin.reply(q, on_tool=lambda n, a, r: tools.append(f"{n}{a}")))
            print(f"{q}\n  ({time.time() - t0:.1f} s{', tittade' if twin._look(q) else ''}) {ans}" + (f"  verktyg: {tools}" if tools else ""))


if __name__ == "__main__":
    main()
