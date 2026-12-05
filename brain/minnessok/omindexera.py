"""Räknar om alla lagrade vektorer med minnestjänstens inbäddning (reranker_server.py, POST /v1/embeddings: bge-m3
finjusterad på Robins minnen). Samma text som när vektorerna skrevs:
  minnen.embedding        text
  exempel.embedding       text
  episoder.embedding      sammanfattning + följ upp + ämnen (tomma rader hoppas över)
  dagbok.embedding        text
  livslogg.embedding      (text eller ämnen) + ämnen;  livslogg.emb_privat  (text + privat) + ämnen
Databasen kopieras först till data/tvilling.fore_omindexering_<tid>.db.
  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\omindexera.py"""
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from openai import OpenAI  # noqa: E402
from robin_brain import config, db  # noqa: E402

URL = "http://127.0.0.1:8799/v1"
cli = OpenAI(base_url=URL, api_key="lokal")


def emb(texter: list[str]) -> list[bytes]:
    ut = []
    for i in range(0, len(texter), 32):
        for e in cli.embeddings.create(model="bge-m3-robin", input=texter[i:i + 32]).data:
            ut.append(np.asarray(e.embedding, dtype=np.float32).tobytes())
    return ut


def main():
    src = config.DATA / "tvilling.db"
    kopia = config.DATA / f"tvilling.fore_omindexering_{datetime.now():%Y%m%d_%H%M}.db"
    shutil.copy2(src, kopia)
    print("kopia:", kopia.name)
    con = db.connect()
    jobb = [
        ("minnen", "SELECT id, text FROM minnen", lambda r: r["text"], "embedding"),
        ("exempel", "SELECT rowid AS id, text FROM exempel", lambda r: r["text"], "embedding"),
        ("episoder", "SELECT id, sammanfattning, folj_upp, amnen FROM episoder WHERE sammanfattning != ''",
         lambda r: f"{r['sammanfattning']} {r['folj_upp'] or ''} {r['amnen'] or ''}", "embedding"),
        ("dagbok", "SELECT rowid AS id, text FROM dagbok", lambda r: r["text"], "embedding"),
        ("livslogg", "SELECT rowid AS id, text, privat, amnen FROM livslogg",
         lambda r: f"{r['text'] or r['amnen'] or '-'} {r['amnen'] or ''}", "embedding"),
        ("livslogg", "SELECT rowid AS id, text, privat, amnen FROM livslogg",
         lambda r: f"{((r['text'] or '') + ' ' + (r['privat'] or '')).strip()} {r['amnen'] or ''}", "emb_privat"),
    ]
    for tabell, sql, text, kol in jobb:
        rader = con.execute(sql).fetchall()
        vek = emb([text(r) for r in rader])
        idk = "id" if tabell in ("minnen", "episoder") else "rowid"
        con.executemany(f"UPDATE {tabell} SET {kol} = ? WHERE {idk} = ?", [(v, r["id"]) for v, r in zip(vek, rader)])
        con.commit()
        print(f"{tabell}.{kol}: {len(rader)} omräknade")
    print("klart")


if __name__ == "__main__":
    main()
