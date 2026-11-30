"""Gör avatarprovets ljud: varje mening i testklipp.json med Robins klonade röst (röstservern på 8792).
Sparas i twin/private/eval/ljud/<id>.wav (privat: Robins röst).

  brain\\.venv\\Scripts\\python.exe twin\\eval\\gor_testklipp.py
"""
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "private" / "eval" / "ljud"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for k in json.loads((HERE / "testklipp.json").read_text(encoding="utf-8"))["klipp"]:
        f = OUT / f"{k['id']}.wav"
        if f.exists():
            continue
        req = urllib.request.Request("http://127.0.0.1:8792/say", data=k["text"].encode("utf-8"), method="POST")
        f.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        print("klar:", f.name, flush=True)


if __name__ == "__main__":
    main()
