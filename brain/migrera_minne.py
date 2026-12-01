"""Uppgraderar den riktiga databasen till minnet v2 (en gång): säkerhetskopia, Robins samtal tolkas om med den nya
skrivvägen (v1 tappade det mesta), barnens samtal får fakta för första gången, och en första sömn.

  brain\\.venv\\Scripts\\python.exe brain\\migrera_minne.py
"""
import shutil
import sys
import time

from openai import OpenAI

from robin_brain import bakgrund, config, db, somn
from robin_brain.memory import Memory


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src = config.DATA / "tvilling.db"
    bak = config.DATA / f"tvilling.fore_minne_v2_{time.strftime('%Y%m%d_%H%M')}.db"
    shutil.copy2(src, bak)
    print("säkerhetskopia:", bak.name)
    con = db.connect()
    client = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
    mem = Memory(con, client)
    before = mem.counts()
    con.execute("DELETE FROM komprimering WHERE person = ?", (config.OWNER,))  # tolka om Robins samtal
    con.commit()
    t0 = time.time()
    r = bakgrund.efter_samtal(con, client, mem, quiet_s=60)
    print(f"skrivväg: {r['episoder']} episoder, {r['fakta']} fakta, {r['stangda']} stängda ({time.time() - t0:.0f} s)")
    t0 = time.time()
    print("sömn:", somn.kor(con, client, mem), f"({time.time() - t0:.0f} s)")
    after = mem.counts()
    print(f"minnen före {before['alla']} -> efter {after['alla']} gällande, {after['stangda']} stängda")
    print("entiteter:", con.execute("SELECT COUNT(*) FROM entiteter").fetchone()[0],
          "dagbok:", con.execute("SELECT COUNT(*) FROM dagbok").fetchone()[0])
    print("kärnlagret:")
    for row in con.execute("SELECT text, lager, person FROM karna"):
        print(f"  - [{row['lager'] if row['lager'] == 'familj' else row['person']}] {row['text']}")


if __name__ == "__main__":
    main()
