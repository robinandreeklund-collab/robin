"""Fler träningsfrågor till finjusteringen (finjustera.py): fyra frågor per minne som INTE finns i testsetets facit,
skrivna av den lokala modellen (en direkt, en vardaglig, en indirekt och en på engelska). Skriver d2q_extra.json
(gitignorerad: brain/data/minnessok/).
  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\fler_fragor.py"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from openai import OpenAI  # noqa: E402
from robin_brain import config, db  # noqa: E402

D = config.DATA / "minnessok"
SYSTEM = ("Du hjälper till att träna minnet hos Robins digitala tvilling. Du får ett minne. Skriv fyra frågor som "
          "minnet svarar på, som någon skulle kunna ställa till tvillingen med rösten: 1) en tydlig fråga på svenska, "
          "2) en vardaglig och kort fråga på svenska, gärna med 'du' eller 'pappa' i stället för namn, 3) en indirekt "
          "fråga på svenska som inte använder minnets ord alls, 4) en fråga på engelska. Omformulera, kopiera inte "
          "minnets ord. Svara bara med JSON: {\"fragor\": [\"...\", \"...\", \"...\", \"...\"]}")
con = db.connect()
test = {i for f in json.loads((D / "testset.json").read_text(encoding="utf-8")) for i in f["facit"]}
rader = [(r["id"], r["text"]) for r in con.execute("SELECT id, text FROM minnen WHERE giltig_till IS NULL") if r["id"] not in test]
cli = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")


def fraga(rad):
    mid, text = rad
    try:
        r = cli.chat.completions.create(model=config.CHAT_MODEL, temperature=0.8, max_tokens=300,
                                        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                                        extra_body={"reasoning_effort": "none"})
        m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
        return mid, [q.strip() for q in json.loads(m.group(0))["fragor"] if isinstance(q, str) and len(q.strip()) > 5][:4] if m else []
    except Exception:  # noqa: BLE001
        return mid, []


ut = {}
with ThreadPoolExecutor(2) as ex:  # LM Studio kör med två parallella platser
    for i, (mid, qs) in enumerate(ex.map(fraga, rader)):
        if qs:
            ut[str(mid)] = qs
        if i % 50 == 0:
            print(f"{i}/{len(rader)}", flush=True)
(D / "d2q_extra.json").write_text(json.dumps(ut, ensure_ascii=False, indent=0), encoding="utf-8")
print(f"{sum(len(v) for v in ut.values())} frågor till {len(ut)} minnen -> d2q_extra.json")
