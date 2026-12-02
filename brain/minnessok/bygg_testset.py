"""Testsetet för minnessökningen: frågor med facit (vilka minnen som svarar på frågan).

Syntetiskt: ett stratifierat urval minnen (lika många per tema). För varje minne skriver den lokala modellen två frågor
som en familjemedlem kunde ställa med rösten: en direkt och en vardaglig/indirekt, omformulerade (inte samma ord som
minnet). Facit = minnet + dess nästan-dubbletter (likhet >= 0,90).
Handskrivna frågor (svåra fall) läggs till av handskrivna.json om filen finns.

Skriver brain/data/minnessok/testset.json (gitignorerad: innehåller familjens minnen).
  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\bygg_testset.py [per_tema=10]"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from openai import OpenAI
from robin_brain import config, db, llm

UT = config.DATA / "minnessok"
UT.mkdir(parents=True, exist_ok=True)
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SYSTEM = ("Du hjälper till att testa minnet hos Robins digitala tvilling. Du får ett minne. Skriv två frågor på svenska "
          "som någon i familjen (Robin själv, hans fru Evelina eller barnen Elton 10, Ellie 8, Tula 2) skulle kunna ställa "
          "till tvillingen med rösten, och som minnet svarar på. 1) 'direkt': en tydlig fråga. 2) 'vardaglig': som man "
          "faktiskt pratar, kortare, gärna indirekt eller med 'du', 'mamma', 'pappa' i stället för namn. Använd INTE samma "
          "ord som i minnet när det går: omformulera. Frågan ska gå att svara på med minnet.")

con = db.connect()
cli = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
rows = con.execute("SELECT id, text, tema, lager, embedding FROM minnen WHERE giltig_till IS NULL").fetchall()
random.seed(42)
per_tema = defaultdict(list)
for r in rows:
    if len(r["text"]) >= 35:
        per_tema[r["tema"] or "ovrigt"].append(r)
urval = []
for tema, rr in per_tema.items():
    urval += random.sample(rr, min(PER, len(rr)))
mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
mat /= np.linalg.norm(mat, axis=1, keepdims=True)
idx = {r["id"]: i for i, r in enumerate(rows)}
fragor = []
for n, r in enumerate(urval):
    out = llm.chat_json(cli, SYSTEM, f"Minnet: {r['text']}\n\nSvara som {{\"direkt\": \"...\", \"vardaglig\": \"...\"}}.",
                        temperature=0.6, max_tokens=300) or {}
    sims = mat @ mat[idx[r["id"]]]
    facit = sorted({rows[i]["id"] for i in np.where(sims >= 0.90)[0]} | {r["id"]})
    for typ in ("direkt", "vardaglig"):
        q = (out.get(typ) or "").strip()
        if q:
            fragor.append({"fraga": q, "facit": facit, "typ": typ, "tema": r["tema"], "lager": r["lager"],
                           "kalla": "syntetisk", "minne": r["text"]})
    if n % 20 == 0:
        print(n, len(urval), q, flush=True)
hand = Path(__file__).with_name("handskrivna.json")
if (config.DATA / "minnessok" / "handskrivna.json").exists():
    hand = config.DATA / "minnessok" / "handskrivna.json"
if hand.exists():
    for h in json.loads(hand.read_text(encoding="utf-8")):
        fragor.append({**h, "kalla": "handskriven"})
(UT / "testset.json").write_text(json.dumps(fragor, ensure_ascii=False, indent=1), encoding="utf-8")
print("frågor:", len(fragor), "minnen i urvalet:", len(urval))
