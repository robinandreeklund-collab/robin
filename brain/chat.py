"""Prata med tvillingen i terminalen (text). Röst och ansikte kopplas på senare.

  .venv\\Scripts\\python.exe chat.py                 # som Robin (ägare)
  .venv\\Scripts\\python.exe chat.py --vem elsa      # som ett av barnen
  .venv\\Scripts\\python.exe chat.py --vem elsa "Hej pappa!"   # en replik och avsluta
"""
import argparse
import sys
import time

from robin_brain import Twin


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--vem", default="robin", help="vem som pratar (namn)")
    ap.add_argument("--visa-verktyg", action="store_true", help="skriv ut verktygsanrop")
    ap.add_argument("text", nargs="*")
    args = ap.parse_args()

    twin = Twin(args.vem)
    on_tool = (lambda n, a, r: print(f"\n  [{n} {a} -> {r}]", flush=True)) if args.visa_verktyg else None

    def say(text):
        t0 = time.perf_counter()
        first = None
        print("Robin: ", end="", flush=True)
        for part in twin.reply(text, on_tool=on_tool):
            if first is None:
                first = time.perf_counter() - t0
            print(part, end="", flush=True)
        print(f"\n  ({first or 0:.2f} s till första ordet, {time.perf_counter() - t0:.2f} s totalt)\n")

    if args.text:
        say(" ".join(args.text))
        return
    print(f"Pratar som {args.vem}. Tom rad avslutar.\n")
    while True:
        try:
            text = input(f"{args.vem}: ").strip()
        except EOFError:
            break
        if not text:
            break
        say(text)


if __name__ == "__main__":
    main()
