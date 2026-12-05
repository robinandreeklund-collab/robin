"""Finjustering av minnesmodellerna på Robins egna minnen (sentence-transformers), med ärlig utvärdering.

  data         träningsdata: d2q-frågor (d2q.json) -> rätt minne + svåra fel (som grundmodellen rankar högt)
  inbaddning   finjustera bge-m3 (MultipleNegativesRankingLoss med svåra fel, Matryoshka)
  reranker     finjustera bge-reranker-v2-m3 (listwise: ett rätt minne mot flera svåra fel)
  utvardera    grundmodell mot finjusterad: recall@1/5/10 och MRR@10, syntetiska och handskrivna frågor var för sig

Läckage: minnen i testsetets facit (testset.json) är helt borta ur träningen, både som rätt svar och som fel.
Modellerna sparas i brain/data/modeller/ (gitignorerad): vikterna innehåller familjens minnen och laddas aldrig upp.
Körs i röstens venv (torch + sentence-transformers):
  twin\\voice\\.venv\\Scripts\\python.exe brain\\minnessok\\finjustera.py data|inbaddning|reranker|utvardera"""
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROT = Path(__file__).resolve().parents[1]
DATA = ROT / "data"
D = DATA / "minnessok"
UT = DATA / "modeller"
UT.mkdir(parents=True, exist_ok=True)
BAS_INB, BAS_RR = "BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"
FIN_INB, FIN_RR = UT / "bge-m3-robin", UT / "reranker-robin"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(7)
torch.manual_seed(7)


def minnen() -> dict[int, str]:
    con = sqlite3.connect(DATA / "tvilling.db")
    rader = con.execute("SELECT id, text FROM minnen WHERE giltig_till IS NULL").fetchall()
    con.close()
    return {i: t for i, t in rader}


def testset() -> list[dict]:
    return json.loads((D / "testset.json").read_text(encoding="utf-8"))


def testminnen(ts) -> set[int]:
    return {i for f in ts for i in f["facit"]}


def ladda_inb(namn):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(str(namn), device=DEV)
    m.max_seq_length = 256
    return m


def koda(m, texter, bs=64) -> np.ndarray:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
        return m.encode(texter, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)


# ---------------- data ----------------
def bygg_data():
    mm, ts = minnen(), testset()
    test = testminnen(ts)
    d2q = json.loads((D / "d2q.json").read_text(encoding="utf-8"))
    if (D / "d2q_extra.json").exists():  # fler_fragor.py: fyra frågor till (nästan) varje träningsminne
        for k, v in json.loads((D / "d2q_extra.json").read_text(encoding="utf-8")).items():
            d2q[k] = list(d2q.get(k, [])) + v
    tran = {int(k): v for k, v in d2q.items() if int(k) in mm and int(k) not in test}
    korpus = {i: t for i, t in mm.items() if i not in test}  # fel hämtas bara bland träningsminnen
    ids = list(korpus)
    print(f"minnen {len(mm)}, i testets facit {len(test)}, träningsminnen med frågor {len(tran)}, korpus för fel {len(ids)}")
    m = ladda_inb(BAS_INB)
    E = koda(m, [korpus[i] for i in ids])
    par = []
    for mid, fragor in tran.items():
        pos = E[ids.index(mid)]
        for q in fragor:
            qv = koda(m, [q])[0]
            sim = E @ qv
            ordning = np.argsort(-sim)
            fel = []
            for j in ordning[:40]:
                cand = ids[j]
                if cand == mid or float(E[j] @ pos) >= 0.9:  # samma minne eller nästan-dubblett: inte ett fel
                    continue
                fel.append(korpus[cand])
                if len(fel) >= 7:
                    break
            par.append({"fraga": q, "ratt": korpus[mid], "fel": fel, "minne": mid})
    random.shuffle(par)
    (D / "trana.json").write_text(json.dumps(par, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(par)} träningspar med svåra fel -> {D / 'trana.json'}")


# ---------------- inbäddningen ----------------
def trana_inb(epoker=2, bs=32, lr=2e-5):
    from sentence_transformers import losses
    par = json.loads((D / "trana.json").read_text(encoding="utf-8"))
    m = ladda_inb(BAS_INB)
    # Ordförrådets inbäddningar (250 000 x 1024) fryses: halva modellen, och det är ordens betydelse i sammanhang
    # (lagren ovanför) som ska lära sig familjens ord, inte själva ordlistan. Sparar grafikminne.
    for n, p in m.named_parameters():
        if "embeddings" in n:
            p.requires_grad = False
    m[0].auto_model.gradient_checkpointing_enable()
    bas = losses.MultipleNegativesRankingLoss(m, scale=20.0)
    loss = losses.MatryoshkaLoss(m, bas, matryoshka_dims=[1024, 512, 256])
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steg_tot = epoker * (len(par) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steg_tot // 10)) * max(0.0, 1 - s / steg_tot))
    m.train()
    steg, t0 = 0, time.time()
    for ep in range(epoker):
        random.shuffle(par)
        for i in range(0, len(par) - bs + 1, bs):
            b = par[i:i + bs]
            # ett svårt fel per par (slumpat ur de sju), plus alla andras rätta svar och fel som fel i satsen
            a, p, n = [x["fraga"] for x in b], [x["ratt"] for x in b], [random.choice(x["fel"]) if x["fel"] else x["ratt"] for x in b]
            feats = [m.tokenize(t) for t in (a, p, n)]
            feats = [{k: (v.to(DEV) if hasattr(v, "to") else v) for k, v in f.items()} for f in feats]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                l = loss(feats, None)
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            steg += 1
            if steg % 20 == 0:
                print(f"  epok {ep + 1} steg {steg}/{steg_tot} förlust {l.item():.4f} ({time.time() - t0:.0f} s)", flush=True)
    m.eval()
    m.save(str(FIN_INB))
    print("sparad:", FIN_INB)


# ---------------- rerankern ----------------
def trana_rr(epoker=2, grupp=8, bs=4, lr=1e-5):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    par = [x for x in json.loads((D / "trana.json").read_text(encoding="utf-8")) if len(x["fel"]) >= grupp - 1]
    tok = AutoTokenizer.from_pretrained(BAS_RR)
    m = AutoModelForSequenceClassification.from_pretrained(BAS_RR).to(DEV)
    for n, p in m.named_parameters():
        if "embeddings" in n:
            p.requires_grad = False
    m.gradient_checkpointing_enable()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steg_tot = epoker * (len(par) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steg_tot // 10)) * max(0.0, 1 - s / steg_tot))
    m.train()
    steg, t0 = 0, time.time()
    for ep in range(epoker):
        random.shuffle(par)
        for i in range(0, len(par) - bs + 1, bs):
            q, d = [], []
            for x in par[i:i + bs]:  # grupp: [rätt, fel x (grupp-1)], rätt först
                for t in [x["ratt"]] + random.sample(x["fel"], grupp - 1):
                    q.append(x["fraga"])
                    d.append(t)
            enc = tok(q, d, padding=True, truncation=True, max_length=320, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                logit = m(**enc).logits.view(-1, grupp).float()
            l = torch.nn.functional.cross_entropy(logit, torch.zeros(logit.size(0), dtype=torch.long, device=DEV))
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            steg += 1
            if steg % 25 == 0:
                print(f"  epok {ep + 1} steg {steg}/{steg_tot} förlust {l.item():.4f} ({time.time() - t0:.0f} s)", flush=True)
    m.eval()
    m.save_pretrained(str(FIN_RR))
    tok.save_pretrained(str(FIN_RR))
    print("sparad:", FIN_RR)


# ---------------- utvärdering ----------------
def matt(rank_lists, ts):
    def r_at(k, sel):
        return float(np.mean([any(i in f["facit"] for i in r[:k]) for r, f in sel])) if sel else 0.0

    def mrr(sel):
        out = []
        for r, f in sel:
            pos = next((j for j, i in enumerate(r[:10]) if i in f["facit"]), None)
            out.append(0.0 if pos is None else 1 / (pos + 1))
        return float(np.mean(out)) if out else 0.0
    rad = {}
    for namn, filt in (("alla", lambda f: True), ("syntetiska", lambda f: f["kalla"] == "syntetisk"),
                       ("handskrivna", lambda f: f["kalla"] == "handskriven")):
        sel = [(r, f) for r, f in zip(rank_lists, ts) if filt(f)]
        rad[namn] = {"n": len(sel), "R@1": round(r_at(1, sel), 3), "R@5": round(r_at(5, sel), 3),
                     "R@10": round(r_at(10, sel), 3), "MRR@10": round(mrr(sel), 3)}
    return rad


def rerank(tok, m, q, texter):
    enc = tok([q] * len(texter), texter, padding=True, truncation=True, max_length=320, return_tensors="pt").to(DEV)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
        return m(**enc).logits.view(-1).float().cpu().numpy()


def utvardera():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    mm, ts = minnen(), testset()
    ids = list(mm)
    ut = {}
    rang = {}
    for namn, sokvag in (("bge-m3 (grund)", BAS_INB), ("bge-m3 (finjusterad)", FIN_INB)):
        if namn.endswith("(finjusterad)") and not FIN_INB.exists():
            continue
        m = ladda_inb(sokvag)
        E = koda(m, [mm[i] for i in ids])
        Q = koda(m, [f["fraga"] for f in ts])
        t = time.perf_counter()
        r = [[ids[j] for j in np.argsort(-(E @ q))[:30]] for q in Q]
        rang[namn] = r
        ut[namn] = matt(r, ts)
        for dim in (512, 256):  # Matryoshka: kortade vektorer
            Ed, Qd = E[:, :dim] / np.linalg.norm(E[:, :dim], axis=1, keepdims=True), Q[:, :dim] / np.linalg.norm(Q[:, :dim], axis=1, keepdims=True)
            ut[f"{namn} {dim} dim"] = matt([[ids[j] for j in np.argsort(-(Ed @ q))[:30]] for q in Qd], ts)
        del m
        torch.cuda.empty_cache()
    bast = "bge-m3 (finjusterad)" if "bge-m3 (finjusterad)" in rang else "bge-m3 (grund)"
    for namn, sokvag in (("+ reranker (grund)", BAS_RR), ("+ reranker (finjusterad)", FIN_RR)):
        if namn.endswith("(finjusterad)") and not FIN_RR.exists():
            continue
        tok = AutoTokenizer.from_pretrained(str(sokvag))
        m = AutoModelForSequenceClassification.from_pretrained(str(sokvag)).to(DEV).eval()
        nya, t = [], time.perf_counter()
        for r, f in zip(rang[bast], ts):
            topp = r[:10]  # som i drift (RERANK_N = 10)
            p = rerank(tok, m, f["fraga"], [mm[i] for i in topp])
            nya.append([topp[j] for j in np.argsort(-p)] + r[10:])
        ut[f"{bast} {namn}"] = matt(nya, ts)
        ut[f"{bast} {namn}"]["ms_per_fraga"] = round((time.perf_counter() - t) * 1000 / len(ts), 1)
        del m
        torch.cuda.empty_cache()
    (D / "finjustering_resultat.json").write_text(json.dumps(ut, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in ut.items():
        print(f"{k:58s} " + "  ".join(f"{d}: R@1 {v[d]['R@1']:.3f} R@5 {v[d]['R@5']:.3f} MRR {v[d]['MRR@10']:.3f} (n={v[d]['n']})"
                                       for d in ("syntetiska", "handskrivna")))


if __name__ == "__main__":
    {"data": bygg_data, "inbaddning": trana_inb, "reranker": trana_rr, "utvardera": utvardera}[sys.argv[1]]()
