"""Utvärdering av minnessökningen: samma frågor och facit, många metoder. Mäter träffsäkerhet (recall@1/3/5/10, MRR@10)
och tid. Ingen databas ändras.

Metoder (första steget):
  prod       Memory.search som i dag (sammanvägd: bge-m3 + BM25 + entiteter + nyligen/säkerhet/användning)
  dense      bara bge-m3-likhet
  bm25       bara FTS5/BM25 (exakta ord)
  rrf        Reciprocal Rank Fusion av dense och bm25
  rrf_ent    rrf + entitetsträff (namn i frågan som minnet handlar om)
  kontext    bge-m3 på minnen med tema och personnamn framför texten (kontextuell inbäddning)
  hyde       frågan + ett påhittat svar från språkmodellen inbäddat (HyDE)
Andra steget (på topp 20 från en första metod):
  llmrank    språkmodellen sorterar kandidaterna (listwise)

  brain\\.venv\\Scripts\\python.exe brain\\minnessok\\utvardera.py [metod,metod] [--llm-modell namn] [--max N]"""
import json, math, re, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from openai import OpenAI
from robin_brain import config, db, entiteter, llm
from robin_brain.memory import Memory

D = config.DATA / "minnessok"
fragor = json.loads((D / "testset.json").read_text(encoding="utf-8"))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
METODER = args[0].split(",") if args else ["prod", "dense", "bm25", "rrf", "rrf_ent", "kontext"]
MAX = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
LLM_MODELL = sys.argv[sys.argv.index("--llm-modell") + 1] if "--llm-modell" in sys.argv else config.CHAT_MODEL
if MAX:
    fragor = fragor[:MAX]

con = db.connect()
cli = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
mem = Memory(con, cli)
rows = con.execute("SELECT id, text, tema, lager, person, kategori, embedding FROM minnen WHERE giltig_till IS NULL").fetchall()
ids = [r["id"] for r in rows]
pos = {i: n for n, i in enumerate(ids)}
M = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
M /= np.linalg.norm(M, axis=1, keepdims=True)
cache_f = D / "emb_cache.json"
cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}


def emb(texts):  # noqa: E302
    nya = [t for t in texts if t not in cache]
    for i in range(0, len(nya), 64):
        r = cli.embeddings.create(model=config.EMBED_MODEL, input=nya[i:i + 64])
        for t, e in zip(nya[i:i + 64], r.data):
            cache[t] = e.embedding
    v = np.array([cache[t] for t in texts], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def bm25_rank(q):
    words = [w for w in re.findall(r"[\wåäöÅÄÖ]+", q.lower()) if len(w) > 2]
    if not words:
        return []
    fq = " OR ".join(f'"{w}"' for w in words[:12])
    try:
        return [r[0] for r in con.execute("SELECT rowid FROM minnen_fts WHERE minnen_fts MATCH ? ORDER BY bm25(minnen_fts)", (fq,))
                if r[0] in pos]
    except Exception:
        return []


ENT = entiteter.of_memories(con, ids)
ENT_NAMN = {r["id"]: r["namn"] for r in con.execute("SELECT id, namn FROM entiteter")}


def rrf(*listor, k=60, vikter=None):
    s = {}
    for li, lista in enumerate(listor):
        w = (vikter or [1] * len(listor))[li]
        for rank, i in enumerate(lista):
            s[i] = s.get(i, 0) + w / (k + rank + 1)
    return sorted(s, key=lambda i: -s[i])


# kontextuell inbäddning: tema + personer framför texten
KTXT = []
for r in rows:
    namn = sorted({ENT_NAMN[e] for e in ENT.get(r["id"], set()) if e in ENT_NAMN})
    KTXT.append(f"{r['tema'] or ''} · {', '.join(namn)}: {r['text']}")
MK = None


AKTUELL_VEM = "robin"
REL = {  # vem som frågar -> ord -> vem det betyder
    "_barn": {"mamma": "Evelina", "pappa": "Robin", "farmor": "Petra", "farfar": "Göran", "mormor": "Carina",
              "morfar": "Micke", "moster kajsa": "Kajsa", "farbror": "Rasmus", "du": "Robin", "dig": "Robin", "din": "Robins",
              "dina": "Robins", "ditt": "Robins"},
    "robin": {"mamma": "Petra", "pappa": "Göran", "frugan": "Evelina", "min fru": "Evelina", "jag": "Robin",
              "mig": "Robin", "min": "Robins", "mina": "Robins", "du": "Robin", "dig": "Robin", "din": "Robins", "dina": "Robins"},
    "evelina": {"mamma": "Carina", "pappa": "Micke", "min man": "Robin", "du": "Robin", "dig": "Robin", "din": "Robins"},
}


PRONOMEN = {"du", "dig", "din", "dina", "ditt", "jag", "mig", "min", "mina"}


def relativ(q, vem):
    tabell = REL["_barn"] if vem in ("elton", "ellie", "tula") else REL.get(vem, REL["robin"])
    hitta = sorted({namn for ord_, namn in tabell.items() if ord_ not in PRONOMEN and re.search(rf"(?<![\wåäö]){re.escape(ord_)}(?![\wåäö])", q.lower())})
    return f"{q} ({', '.join(hitta)})" if hitta else q


D2Q_IDX, D2Q_M = [], None
if (D / "d2q.json").exists():
    _d2q = json.loads((D / "d2q.json").read_text(encoding="utf-8"))
    _txt = []
    for mid, qs in _d2q.items():
        if int(mid) in pos:
            for qq in qs:
                D2Q_IDX.append((len(_txt), pos[int(mid)])); _txt.append(qq)
    if _txt:
        D2Q_M = emb(_txt)


def metod(namn, q, qv):
    global MK
    if namn == "prod":
        out = mem.search(q, "robin", True, k=10, min_score=0.0, vec=qv, ents=entiteter.mentions(con, q), track=False)
        return [m["id"] for m in out]
    if namn.startswith("prodw:"):  # prod med andra vikter, t.ex. prodw:bm25=0,nyligen=0
        import robin_brain.memory as mm
        spar = dict(mm.W)
        for kv in namn[6:].split(";"):
            k_, v_ = kv.split("=")
            mm.W[k_] = float(v_)
        out = mem.search(q, "robin", True, k=10, min_score=0.0, vec=qv, ents=entiteter.mentions(con, q), track=False)
        mm.W.clear(); mm.W.update(spar)
        return [m["id"] for m in out]
    if namn == "prod_skarp":  # som i appen: k=5, tröskel 0,40, budget 900 tecken
        out = mem.search(q, "robin", True, k=5, min_score=0.40, vec=qv, ents=entiteter.mentions(con, q),
                         budget_chars=900, track=False)
        return [m["id"] for m in out]
    if namn == "dense":
        return [ids[i] for i in np.argsort(-(M @ qv))[:50]]
    if namn == "dense_ers":  # ersätt släktordet med namnet (bara handskrivna har 'vem')
        q2 = q
        tabell = REL["_barn"] if AKTUELL_VEM in ("elton", "ellie", "tula") else REL.get(AKTUELL_VEM, REL["robin"])
        for ord_, nm in tabell.items():
            if ord_ not in PRONOMEN:
                q2 = re.sub(rf"(?<![\wåäö]){re.escape(ord_)}(?![\wåäö])", nm, q2, flags=re.I)
        v = emb([q2])[0] if q2 != q else qv
        return [ids[i] for i in np.argsort(-(M @ v))[:50]]
    if namn == "dense_rel":  # "mamma", "farmor", "du" ... översatt efter vem som frågar
        q2 = relativ(q, AKTUELL_VEM)
        v = emb([q2])[0] if q2 != q else qv
        return [ids[i] for i in np.argsort(-(M @ v))[:50]]
    if namn == "dense_mix":
        global MK
        if MK is None:
            MK = emb(KTXT)
        return [ids[i] for i in np.argsort(-((M + MK) @ qv))[:50]]
    if namn.startswith("d2qa"):  # additivt: likhet mot minnet + w * bästa frågan
        w = float(namn.split(":")[1])
        s = M @ qv
        sq = np.zeros(len(ids), dtype=np.float32)
        for i, n in D2Q_IDX:
            sq[n] = max(sq[n], float(D2Q_M[i] @ qv))
        return [ids[i] for i in np.argsort(-(s + w * sq))[:50]]
    if namn.startswith("d2q"):  # minnet + genererade frågor: max(likhet mot minnet, w * likhet mot frågorna)
        w = float(namn.split(":")[1]) if ":" in namn else 1.0
        s = M @ qv
        sq = np.full(len(ids), -1.0, dtype=np.float32)
        for i, n in D2Q_IDX:
            sq[n] = max(sq[n], float(D2Q_M[i] @ qv))
        return [ids[i] for i in np.argsort(-np.maximum(s, w * sq))[:50]]
    if namn == "bm25":
        return bm25_rank(q)[:50]
    if namn == "rrf":
        return rrf(metod("dense", q, qv), metod("bm25", q, qv))
    if namn == "rrf_ent":
        want = set(entiteter.mentions(con, q))
        enttraff = [i for i in ids if want and ENT.get(i, set()) & want]
        return rrf(metod("dense", q, qv), metod("bm25", q, qv), enttraff, vikter=[1, 1, 0.7])
    if namn == "kontext":
        if MK is None:
            MK = emb(KTXT)
        return [ids[i] for i in np.argsort(-(MK @ qv))[:50]]
    if namn == "kontext_rrf":
        return rrf(metod("kontext", q, qv), metod("bm25", q, qv), metod("dense", q, qv))
    if namn == "hyde":
        h = llm.chat(cli, "Skriv EN kort mening på svenska, som ett minne i tredje person om Robin eller hans familj, "
                     "som skulle kunna svara på frågan. Hitta på detaljer om du inte vet.", q, temperature=0.0, max_tokens=60,
                     model=LLM_MODELL)
        hv = emb([q + " " + h])[0]
        return [ids[i] for i in np.argsort(-(M @ hv))[:50]]
    if namn == "hyde_rrf":
        return rrf(metod("hyde", q, qv), metod("dense", q, qv), metod("bm25", q, qv))
    if namn.startswith("ce"):  # cross-encoder (reranker_server.py) på topp N från dense; cemix:N:a blandar in dense
        delar = namn.split(":")
        n_ = int(delar[1]) if len(delar) > 1 else 20
        a_ = float(delar[2]) if len(delar) > 2 else 0.0
        s = M @ qv
        kand = [int(i) for i in np.argsort(-s)[:n_]]
        import urllib.request
        req = urllib.request.Request("http://127.0.0.1:8799/rerank", data=json.dumps(
            {"fraga": q, "texter": [rows[i]["text"] for i in kand]}).encode())
        p = json.loads(urllib.request.urlopen(req, timeout=30).read())["poang"]
        sc = [1 / (1 + math.exp(-x)) + a_ * float(s[i]) for x, i in zip(p, kand)]
        ordn = [kand[j] for j in np.argsort(-np.array(sc))]
        return [ids[i] for i in ordn] + [ids[i] for i in np.argsort(-s)[n_:50]]
    if namn.startswith("llmrank"):
        bas = namn.split(":")[1] if ":" in namn else "rrf_ent"
        kand = metod(bas, q, qv)[:20]
        lista = "\n".join(f"{n}. {rows[pos[i]]['text'][:200]}" for n, i in enumerate(kand))
        out = llm.chat_json(cli, "Du sorterar minnen efter hur bra de svarar på en fråga från Robins familj. Svara bara "
                            "med JSON.", f"Fråga: {q}\nMinnen:\n{lista}\n\nGe numren på de 8 minnen som bäst svarar på "
                            "frågan, bäst först. Svara som {\"ordning\": [3, 0, 7]}.", temperature=0.0, max_tokens=80,
                            model=LLM_MODELL) or {}
        ordn = [kand[n] for n in out.get("ordning", []) if isinstance(n, int) and 0 <= n < len(kand)]
        return ordn + [i for i in kand if i not in ordn]
    raise SystemExit("okänd metod " + namn)


def matt(rank, facit):
    f = set(facit)
    r = {k: float(any(i in f for i in rank[:k])) for k in (1, 3, 5, 10)}
    rr = next((1 / (n + 1) for n, i in enumerate(rank[:10]) if i in f), 0.0)
    return r, rr


QV = emb([f["fraga"] for f in fragor])
cache_f.write_text(json.dumps(cache), encoding="utf-8")
res = {}
for mnamn in METODER:
    R = {k: [] for k in (1, 3, 5, 10)}; MRR = []; tid = []; per_kalla = {}
    for f, qv in zip(fragor, QV):
        AKTUELL_VEM = f.get("vem", "robin")
        globals()["AKTUELL_VEM"] = AKTUELL_VEM
        t0 = time.perf_counter()
        rank = metod(mnamn, f["fraga"], qv)
        tid.append((time.perf_counter() - t0) * 1000)
        r, rr = matt(rank, f["facit"])
        for k in R:
            R[k].append(r[k])
        MRR.append(rr)
        per_kalla.setdefault(f["kalla"], []).append(r[5])
    res[mnamn] = {"R@1": np.mean(R[1]), "R@3": np.mean(R[3]), "R@5": np.mean(R[5]), "R@10": np.mean(R[10]),
                  "MRR": np.mean(MRR), "ms_p50": statistics.median(tid), "ms_p95": sorted(tid)[int(len(tid) * 0.95) - 1],
                  **{f"R@5_{k}": np.mean(v) for k, v in per_kalla.items()}}
    print(f"{mnamn:16s} " + "  ".join(f"{k} {v:.3f}" if not k.startswith("ms") else f"{k} {v:.0f}" for k, v in res[mnamn].items()),
          flush=True)
cache_f.write_text(json.dumps(cache), encoding="utf-8")
ut = D / "resultat.json"
gammalt = json.loads(ut.read_text(encoding="utf-8")) if ut.exists() else {}
gammalt.update({k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()})
ut.write_text(json.dumps(gammalt, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(fragor)} frågor")
