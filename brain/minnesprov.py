"""Minnesprovet: mäter tvillingens minne (skriv + läs) med facit, och hur snabbt det är.

Del 1, sandlåda: en tom databas i brain/data/minnesprov_sandlada/ (aldrig den riktiga). En påhittad tiodagarshistoria
(brain/data/minnesprov.json, gitignorerad: den har familjens namn) skrivs in som samtal med riktiga tidsstämplar,
bakgrundsarbetet körs (episoder, fakta, sömn), och tvillingen får svara på frågor med facit: fakta, uppdaterade fakta,
tid, löften, barnens samtal, smeknamn och frågor där rätt svar är "vet inte".
Del 2, riktiga: några frågor mot en kopia av den riktiga databasen.

Mäter: träffsäkerhet per kategori, tid för minnets förberedelse och tid till första ordet.

  brain\\.venv\\Scripts\\python.exe brain\\minnesprov.py [--bara-sandlada] [--etikett namn]
"""
import json
import re
import os
import shutil
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL = HERE / "data"
BOX = REAL / "minnesprov_sandlada"
BOX_REAL = REAL / "minnesprov_riktig"
VET_INTE = ["vet inte", "minns inte", "ingen aning", "har inte", "kommer inte ihåg", "osäker", "vet faktiskt inte",
            "har ingen", "inte säker", "inget minne", "berättat", "kan inte"]


def _kopiera_db(mal: Path):
    """Kopia via SQLites backup-API (databasen kör WAL: en filkopia kan missa det senaste)."""
    import sqlite3
    src, dst = sqlite3.connect(REAL / "tvilling.db", timeout=30), sqlite3.connect(str(mal))
    src.backup(dst)
    dst.close()
    src.close()


def setup(box: Path, copy_db: bool):
    if box.exists():
        shutil.rmtree(box)
    box.mkdir(parents=True)
    for f in ("persona.md",):
        if (REAL / f).exists():
            shutil.copy2(REAL / f, box / f)
    if copy_db:
        _kopiera_db(box / "tvilling.db")
    os.environ["ROBIN_DATA"] = str(box)


def judge(q, ans: str) -> bool:
    a = ans.lower()
    if q.get("vet_inte"):  # även "det vet jag tyvärr inte", "det minns jag inte" (svensk ordföljd)
        return any(p in a for p in VET_INTE) or bool(re.search(r"\b(vet|minns|kommer)\b[^.?!]{0,25}\binte\b", a))
    return all(any(alt in a for alt in group) for group in q["maste"]) and not any(w in a for w in q["inte"])


def write_history(con, scen):
    from robin_brain import db  # noqa: F401
    now = datetime.now()
    for s in sorted(scen.get("utfyllnad", []) + scen["samtal"], key=lambda s: -s["dag"]):
        day = (now - timedelta(days=s["dag"])).date()
        h, m = map(int, s["kl"].split(":"))
        t = datetime(day.year, day.month, day.day, h, m)
        if t > now:
            t = now - timedelta(minutes=30)
        for i, line in enumerate(s["repliker"]):
            ts = (t + timedelta(seconds=40 * i)).isoformat(timespec="seconds")
            con.execute("INSERT INTO samtal (person, roll, text, tid) VALUES (?, 'user', ?, ?)", (s["person"], line, ts))
            con.execute("INSERT INTO samtal (person, roll, text, tid) VALUES (?, 'assistant', ?, ?)",
                        (s["person"], "Okej, vad roligt!" if i < 2 else "Mm, berätta mer sen.", ts))
    con.commit()


def background(con, client, memory):
    """Bakgrundsarbetet efter samtal och sömn. Ny väg om den finns, annars den gamla (utgångsläget)."""
    t0 = time.time()
    try:
        from robin_brain import bakgrund
        r = bakgrund.efter_samtal(con, client, memory, quiet_s=0)
        print(f"  skrivväg: {r['episoder']} episoder, {r['fakta']} fakta, {r['stangda']} stängda ({time.time() - t0:.0f} s)",
              flush=True)
        if "--utan-somn" not in sys.argv:
            from robin_brain import somn
            t1 = time.time()
            print(f"  sömn: {somn.kor(con, client, memory)} ({time.time() - t1:.0f} s)", flush=True)
    except ImportError:
        from robin_brain import episoder, komprimering
        episoder.run(con, client, memory, quiet_s=0)
        print("  komprimering:", komprimering.run(con, client, memory, "robin"), flush=True)
    return time.time() - t0


def ask(questions):
    from robin_brain.twin import Twin
    twins, rows = {}, []
    for q in questions:
        tw = twins.setdefault(q["vem"], Twin(q["vem"], save=False))
        tw._history = lambda: []
        t0 = time.perf_counter()
        first, parts = None, []
        for part in tw.reply(q["fraga"]):
            first = first or time.perf_counter() - t0
            parts.append(part)
        ans = "".join(parts).strip()
        prep = getattr(tw, "last_prep_ms", None)
        ok = judge(q, ans)
        rows.append({**q, "svar": ans, "ok": ok, "forsta_ord_s": first or 0, "forberedelse_ms": prep})
        print(f"  {'OK ' if ok else 'FEL'} [{q['kat']}] {q['vem']}: {q['fraga']}\n      -> {ans[:160]}", flush=True)
    return rows


def summary(rows, title):
    print(f"\n== {title}")
    cats = {}
    for r in rows:
        cats.setdefault(r["kat"], []).append(r["ok"])
    for k, v in cats.items():
        print(f"  {k:14} {sum(v)}/{len(v)}")
    tot = sum(r["ok"] for r in rows)
    fo = [r["forsta_ord_s"] for r in rows]
    prep = [r["forberedelse_ms"] for r in rows if r["forberedelse_ms"] is not None]
    print(f"  TOTALT        {tot}/{len(rows)} ({100 * tot / len(rows):.0f} %)   första ordet median {statistics.median(fo):.2f} s"
          + (f", minnets förberedelse median {statistics.median(prep):.0f} ms" if prep else ""))
    return {"ratt": tot, "av": len(rows), "kategorier": {k: [sum(v), len(v)] for k, v in cats.items()},
            "forsta_ord_median_s": statistics.median(fo), "forberedelse_median_ms": statistics.median(prep) if prep else None}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    label = sys.argv[sys.argv.index("--etikett") + 1] if "--etikett" in sys.argv else datetime.now().strftime("%H%M")
    scen = json.loads((REAL / "minnesprov.json").read_text(encoding="utf-8"))
    result = {"etikett": label, "tid": datetime.now().isoformat(timespec="seconds")}

    setup(BOX, copy_db=False)
    from openai import OpenAI

    from robin_brain import config, db
    from robin_brain.memory import Memory
    con = db.connect()
    client = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
    mem = Memory(con, client)
    write_history(con, scen)
    print("bakgrundsarbete ...", flush=True)
    bg = background(con, client, mem)
    n_min = con.execute("SELECT COUNT(*) FROM minnen").fetchone()[0]
    print(f"  {bg:.0f} s, {n_min} minnen", flush=True)
    for r in con.execute("SELECT * FROM minnen ORDER BY id"):
        d = dict(r)
        print(f"    [{d['id']}] {d['text']}" + (f"  (stängt {d.get('giltig_till')})" if d.get("giltig_till") else ""))
    print("frågor ...", flush=True)
    rows = ask(scen["fragor"])
    result["sandlada"] = summary(rows, "SANDLÅDA")
    result["bakgrund_s"] = bg

    if "--bara-sandlada" not in sys.argv:
        # riktiga frågor mot en kopia av den riktiga databasen (ny process-miljö: modulerna läser ROBIN_DATA vid import)
        import importlib

        import robin_brain.config as cfg
        os.environ["ROBIN_DATA"] = str(BOX_REAL)
        if BOX_REAL.exists():
            shutil.rmtree(BOX_REAL)
        BOX_REAL.mkdir(parents=True)
        _kopiera_db(BOX_REAL / "tvilling.db")
        shutil.copy2(REAL / "persona.md", BOX_REAL / "persona.md")
        importlib.reload(cfg)
        cfg.DATA = BOX_REAL
        rows2 = ask(scen["riktiga"])
        result["riktiga"] = summary(rows2, "RIKTIGA (kopia av databasen)")

    log = REAL / "minnesprov_resultat.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"\nsparat i {log.name} (etikett {label})")


if __name__ == "__main__":
    main()
