"""Hämtar in LLF-tagningar som kopierats från telefonen för hand (Android-appen, eller om /Transport inte gick).

  python twin/llf/importera.py <mapp med tagningar från telefonen> [--kor]

Varje tagning från appen är en mapp med take.cptake (JSON) och video. Skriptet läser tiden i take.cptake
(DateTime) och letar upp den stationstagning vars inspelningsfönster (start till stopp i info.json) den
startade i. Den kopieras då till twin/private/livelinkface/<datum>/<tagning>/llf/. Utan --kor visas bara
vad som skulle hända. Inget raderas och inget lämnar datorn.
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

PRIVATE = Path(os.environ.get("LLF_MAPP") or Path(__file__).resolve().parent.parent / "private" / "livelinkface")
MARGINAL = timedelta(seconds=15)  # telefonen startas för hand, ofta någon sekund före eller efter


def tid(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def stationstagningar():
    ut = []
    for info in PRIVATE.glob("*/*/info.json"):
        try:
            d = json.loads(info.read_text("utf-8"))
            ut.append((tid(d["start_skickad"]), tid(d.get("stopp_skickad") or d["start_skickad"]), info.parent))
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return ut


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kalla", type=Path)
    p.add_argument("--kor", action="store_true", help="kopiera på riktigt")
    a = p.parse_args()

    st = stationstagningar()
    if not st:
        sys.exit(f"Hittar inga stationstagningar (info.json) under {PRIVATE}")
    hittade = 0
    for cp in sorted(a.kalla.rglob("*.cptake")):
        take = json.loads(cp.read_text("utf-8"))
        t = tid(take["DateTime"])
        traff = [m for (s, e, m) in st if s - MARGINAL <= t <= e + MARGINAL]
        namn = f"{take.get('Slate', '?')} #{take.get('TakeNumber', '?')} ({t.astimezone():%Y-%m-%d %H:%M:%S})"
        if not traff:
            print(f"ingen matchning   {namn}  {cp.parent}")
            continue
        mal = min(traff, key=lambda m: abs((tid(json.loads((m / 'info.json').read_text('utf-8'))['start_skickad']) - t).total_seconds()))
        dest = mal / "llf"
        print(f"{'kopierar' if a.kor else 'skulle kopiera'}  {namn}  ->  {dest}")
        hittade += 1
        if a.kor:
            dest.mkdir(parents=True, exist_ok=True)
            for f in cp.parent.iterdir():
                if f.is_file():
                    shutil.copy2(f, dest / f.name)
    print(f"{hittade} tagning(ar) matchade." + ("" if a.kor else " Kör med --kor för att kopiera."))


if __name__ == "__main__":
    main()
