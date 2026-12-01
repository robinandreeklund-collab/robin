"""Prov av barnens skolscheman (schema.py) och verktyget barnens_schema genom tvillingen.

  brain\\.venv\\Scripts\\python.exe brain\\test_schema.py          datumtolkning + hämtning
  brain\\.venv\\Scripts\\python.exe brain\\test_schema.py samtal   frågor till tvillingen (språkmodellen)
"""
import json
import sys
from datetime import date

from robin_brain import schema


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    fel = 0
    tis = date(2026, 12, 1)  # en tisdag
    for nar, ska in [("idag", ["2026-12-01"]), ("imorgon", ["2026-12-02"]), ("torsdag", ["2026-12-03"]),
                     ("måndag", ["2026-12-07"]), ("tisdag", ["2026-12-01"]), ("nästa tisdag", ["2026-12-01"]),
                     ("nästa torsdag", ["2026-12-10"]), ("veckan", ["2026-11-30", "2026-12-04"]),
                     ("nästa vecka", ["2026-12-07", "2026-12-11"]), ("2026-12-15", ["2026-12-15"])]:
        ds = [d.isoformat() for d in schema.dagar(nar, tis)]
        r = ds if len(ska) == 1 else [ds[0], ds[-1]]
        ok = r == ska
        fel += not ok
        print(f"{'OK ' if ok else 'FEL'} {nar:14s} -> {r}")
    print(json.dumps(schema.schema("alla", "imorgon"), ensure_ascii=False, indent=1))
    print(f"\nTOTALT: {'alla rätt' if not fel else f'{fel} fel'}")


def samtal():
    from robin_brain.twin import Twin
    sys.stdout.reconfigure(encoding="utf-8")
    for who, lines in {"robin": ["Vad har Elton för lektioner imorgon?", "Har Ellie idrott någon dag den här veckan?",
                                 "När slutar barnen på fredag?"],
                       "ellie": ["Vad har jag i skolan idag?"]}.items():
        t = Twin(who, save=False)
        hist = []
        t._history = lambda h=hist: list(h)

        def log(role, text, messages=None, h=hist):
            h.append({"role": "user", "content": text}) if role == "user" else (
                h.extend(messages) if messages else h.append({"role": "assistant", "content": text}))
        t._log = log
        print(f"\n== {who}")
        for line in lines:
            tools = []
            ans = "".join(t.reply(line, on_tool=lambda n, a, r: tools.append(f"{n} {a}")))
            print(f"> {line}\n  {ans.strip()}  {tools}")


if __name__ == "__main__":
    samtal() if sys.argv[1:] == ["samtal"] else main()
