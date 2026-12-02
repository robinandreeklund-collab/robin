"""Doc2query för minnet: tre korta frågor per minne, som minnet svarar på. Används som extra nycklar vid sökningen
(likhet mot minnet ELLER mot någon av dess frågor). Annan prompt än testsetets, för att inte läcka.
Skriver brain/data/minnessok/d2q.json {minnes-id: [fråga, fråga, fråga]}. Fortsätter där den slutade.
  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\d2q.py [modell]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from openai import OpenAI
from robin_brain import config, db, llm

UT = config.DATA / "minnessok" / "d2q.json"
MODELL = sys.argv[1] if len(sys.argv) > 1 else config.CHAT_MODEL
SYSTEM = ("Ett minne från en familjs digitala assistent. Skriv tre mycket korta frågor (högst 10 ord) som det här minnet "
          "är svaret på: en med namnen utskrivna, en som ett barn kunde säga, och en som frågar efter orsaken eller "
          "sammanhanget. Svenska. Bara frågorna.")


def main():
    con = db.connect()
    cli = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
    klar = json.loads(UT.read_text(encoding="utf-8")) if UT.exists() else {}
    rows = con.execute("SELECT id, text FROM minnen WHERE giltig_till IS NULL").fetchall()
    for n, r in enumerate(rows):
        if str(r["id"]) in klar:
            continue
        out = llm.chat_json(cli, SYSTEM, f"Minnet: {r['text']}\nSvara som {{\"fragor\": [\"...\", \"...\", \"...\"]}}.",
                            temperature=0.4, max_tokens=200, model=MODELL) or {}
        qs = [q.strip() for q in out.get("fragor", []) if isinstance(q, str) and q.strip()][:3]
        if qs:
            klar[str(r["id"])] = qs
        if n % 25 == 0:
            print(n, len(rows), qs, flush=True)
            UT.write_text(json.dumps(klar, ensure_ascii=False, indent=1), encoding="utf-8")
    UT.write_text(json.dumps(klar, ensure_ascii=False, indent=1), encoding="utf-8")
    print("klart", len(klar))


if __name__ == "__main__":
    main()
