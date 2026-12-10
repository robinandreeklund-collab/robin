"""Demominnet: sparar raderna i twin/app/demo_minnen.txt som riktiga minnen i en egen databas (brain/data/demo_minne.db).
Den offentliga tvillingen söker i den när TWIN_DEMO_MINNE pekar på filen, med samma sökning och reranker som det vanliga minnet.
Den riktiga databasen rörs inte. Kräver minnestjänsten (8799).

  brain/.venv/Scripts/python.exe brain/demo_minne.py                 # bygg om databasen
  brain/.venv/Scripts/python.exe brain/demo_minne.py --prov "fråga"  # visa vad som hämtas
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openai import OpenAI  # noqa: E402
from robin_brain import config, db  # noqa: E402
from robin_brain.memory import Memory  # noqa: E402

FIL = config.ROOT / "data" / "demo_minne.db"
RADER = config.ROOT.parent / "twin" / "app" / "demo_minnen.txt"


def oppna() -> Memory:
    return Memory(db.connect(FIL), OpenAI(base_url=config.EMBED_URL, api_key="lm-studio"), "demo")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    mem = oppna()
    if "--prov" in sys.argv:
        mem.rapport = print
        for m in mem.search(sys.argv[sys.argv.index("--prov") + 1], "publik", False, k=7, min_score=-1, budget_chars=2000):
            print(f"{m.get('ce', 0):6.2f}  {m['text'][:130]}")
    else:
        mem.con.execute("DELETE FROM minnen")  # samma fil, så att en öppen tvilling ser ändringen
        mem.con.commit()
        rader = [r.strip() for r in RADER.read_text(encoding="utf-8").splitlines() if r.strip() and not r.startswith("#")]
        for r in rader:
            mem.add(r, "familj", "robin", sakerhet=0.95, kalla="demominnet")
        n = mem.con.execute("SELECT COUNT(*) FROM minnen").fetchone()[0]
        print(f"{n} av {len(rader)} minnen sparade i {FIL}")
