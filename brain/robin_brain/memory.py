"""Faktaminnet (v2): lager, giltighetstid, källa, entiteter och sammanvägd hämtning.

Lager: familj (alla), person (den det gäller + Robin), privat (bara Robin). Vem som får se vad avgörs här i koden,
aldrig av modellen.

v1 (DeerFlows DeerMem): kategori, säkerhet, källa, tema; förstärkning i stället för dubbletter; rättelser väger tyngst;
hybridsökning (FTS5/BM25 + bge-m3).

v2 (2026-11-30, research/minne-sota-2026.md):
- **Giltighetstid** (Zep/Graphiti): giltig_fran/giltig_till. Ett faktum som slutar gälla stängs (giltig_till och
  ersatt_av) i stället för att raderas, så att "vad spelade Elton innan?" fortfarande går att svara på. Vanlig hämtning
  ser bara det som gäller nu.
- **Källa** (Agent Zero Memory): kalla_fran/kalla_till pekar på de exakta replikerna i samtal, vem_sa på vem som sa
  det (Robin, ett barn, träningsrummet). Tvillingens egna repliker blir aldrig fakta.
- **Sammanvägd hämtning** utan språkmodell (AgentMemRec/Mem0 2026): betydelse, exakta ord, entiteter, hur nyligen,
  säkerhet och hur ofta minnet har behövts; nästan-dubbletter bort (MMR) och en budget för hur mycket text som skickas.
- **En inbäddning per mening**: cachen gör att minnen, episoder, skills och exempel delar samma vektor, och att
  förhämtningen medan någon pratar (twin/app) gör hämtningen gratis när meningen är klar.
"""
import math
import time
import queue
import re
import sqlite3
import threading
from collections import OrderedDict
from datetime import datetime

import numpy as np

from . import config, db, entiteter

DUPLICATE_SCORE = 0.93
CORRECTION_REPLACE = 0.80   # en rättelse som liknar ett minne så här mycket ersätter det
MMR_SIM = 0.90              # två minnen som är så här lika: skicka bara det bästa
FIELDS = ("id, text, lager, person, skapad, embedding, kategori, sakerhet, kalla, tema, uppdaterad, giltig_fran, "
          "giltig_till, ersatt_av, kalla_fran, kalla_till, vem_sa, atkomster")
# Vikterna mättes 2026-12-03 (brain/minnessok, 355 frågor med facit): ren bge-m3-likhet träffade bäst (recall@5 0,85
# mot 0,74 för den gamla sammanvägningen). BM25, entiteter, användning, hur nyligen och säkerhet sänkte alla
# träffsäkerheten, så de är avstängda (räknas inte ens ut). Kvar: rättelser vinner och stängda fakta kommer efter.
W = {"bm25": 0.0, "entitet": 0.0, "nyligen": 0.0, "sakerhet": 0.0, "anvand": 0.0, "rattelse": 0.05, "gammal": -0.04}


def same_names(con, a: str, b: str) -> bool:
    """Nämner två meningar samma personer/djur/platser? "Robins barn heter Elton" och "Robins barn heter Ellie" har
    likhet över 0,93 men är olika fakta (mallika meningar med olika namn)."""
    ea, eb = set(entiteter.mentions(con, a)), set(entiteter.mentions(con, b))
    return ea == eb


def _fts_query(text: str) -> str:
    words = [w for w in re.findall(r"[\wåäöÅÄÖ]+", text.lower()) if len(w) > 2]
    return " OR ".join(f'"{w}"' for w in words[:12])


def _key(text: str) -> str:
    return re.sub(r"[^\wåäö ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


class _EmbedCache:
    def __init__(self, n=512):
        self.d: OrderedDict = OrderedDict()
        self.n = n
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.n:
                self.d.popitem(last=False)


EMBED_CACHE = _EmbedCache()   # delas av alla tvillingar i processen
_TRACK_Q: "queue.Queue[list[int]]" = queue.Queue()
_TRACK_THREAD = None


def _track_loop():
    con = sqlite3.connect(config.DATA / "tvilling.db", timeout=30)
    con.execute("PRAGMA synchronous=NORMAL")
    while True:
        ids = _TRACK_Q.get()
        while not _TRACK_Q.empty():  # samla ihop det som hunnit komma
            ids += _TRACK_Q.get_nowait()
        try:
            con.executemany("UPDATE minnen SET atkomster = atkomster + 1, senast_hamtad = ? WHERE id = ?",
                            [(db.now(), i) for i in ids])
            con.commit()
        except Exception as e:  # räknaren får aldrig störa något
            print("minne: räknaren:", e, flush=True)


def _track_async(ids: list[int]):
    global _TRACK_THREAD
    if _TRACK_THREAD is None or not _TRACK_THREAD.is_alive():
        _TRACK_THREAD = threading.Thread(target=_track_loop, daemon=True, name="minnesraknare")
        _TRACK_THREAD.start()
    _TRACK_Q.put(list(ids))


_MAT_CACHE: dict = {}         # (vem, ägare, kategori, gamla) -> (signatur, rader, matris)
_MAT_LOCK = threading.Lock()


_RERANK_NERE = {"t": 0.0}
_RERANK_TRAD = threading.local()  # en öppen anslutning per tråd till minnestjänsten (HTTP/1.1)


def _rerank_anrop(body: bytes, timeout: float) -> bytes:
    """POST /rerank på trådens öppna anslutning. Har tjänsten stängt den (omstart) görs ett nytt försök på en ny."""
    import http.client
    import urllib.parse
    u = urllib.parse.urlparse(config.RERANKER_URL)
    for forsok in (0, 1):
        c = getattr(_RERANK_TRAD, "c", None)
        if c is None:
            c = _RERANK_TRAD.c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        try:
            c.timeout = timeout
            if c.sock is not None:
                c.sock.settimeout(timeout)
            c.request("POST", "/rerank", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise OSError(f"minnestjänsten svarade {r.status}")
            return data
        except (http.client.HTTPException, OSError) as fel:
            c.close()
            _RERANK_TRAD.c = None
            if forsok or isinstance(fel, TimeoutError):  # tidsgränsen: inget nytt försök (svaret väntar inte två gånger)
                raise
    raise OSError("kom aldrig hit")
INB_MS: dict = {}  # textnyckel -> så lång tid inbäddningen tog (den görs ofta i förväg och ligger sedan i cachen)


def rerank(query: str, texter: list[str], timeout: float = 0.4) -> list[float] | None:
    """Cross-encoderns poäng (högre = svarar bättre på frågan), eller None om tjänsten inte svarar. Är den nere
    försöker vi igen först efter 30 s, så att ett svar aldrig väntar på timeouten två gånger i rad."""
    import json as _json
    import time as _time
    import urllib.request
    if not config.RERANKER_URL or not texter or _RERANK_NERE["t"]:
        return None
    try:
        p = _json.loads(_rerank_anrop(_json.dumps({"fraga": query, "texter": texter}).encode("utf-8"), timeout)).get("poang")
        return p if isinstance(p, list) and len(p) == len(texter) else None
    except Exception:  # noqa: BLE001 - utan reranker gäller bge-m3-ordningen
        _rerank_nere()
        return None


def _rerank_nere():
    """Tjänsten svarar inte: inga fler anrop från svaren (på Windows tar en stängd port på localhost ~2 s att neka, så
    varje svar betalade hela timeouten på 0,4 s, Meet-mätningen 2026-12-05). En bakgrundstråd provar var 15:e sekund
    och släpper fram svaren igen när tjänsten svarar."""
    import json as _json
    import threading as _th
    import time as _time
    import urllib.request
    if _RERANK_NERE["t"]:
        return
    _RERANK_NERE["t"] = _time.time()
    print("minne: rerankern svarar inte, sorterar med bge-m3 tills den är tillbaka", flush=True)

    def prova():
        while True:
            _time.sleep(15)
            try:
                req = urllib.request.Request(config.RERANKER_URL + "/rerank", headers={"Content-Type": "application/json"},
                                             data=_json.dumps({"fraga": "prov", "texter": ["prov"]}).encode("utf-8"))
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
                _RERANK_NERE["t"] = 0.0
                print("minne: rerankern är tillbaka", flush=True)
                return
            except Exception:  # noqa: BLE001
                pass
    _th.Thread(target=prova, daemon=True, name="rerank-prov").start()


class Memory:
    def __init__(self, con, client, namn: str = ""):
        self.con, self.namn = con, namn  # namn: skiljer demominnet från det riktiga i cachen
        self.client = client
        if config.EMBED_URL != config.LMSTUDIO_URL:  # språkmodellen på en annan server än minnesmodellen
            from openai import OpenAI
            self.client = OpenAI(base_url=config.EMBED_URL, api_key="lm-studio")

    # ---------------- vektorer ----------------
    def _embed(self, texts: list[str]) -> np.ndarray:
        keys = [_key(t) for t in texts]
        out = [EMBED_CACHE.get(k) for k in keys]
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            t0 = time.perf_counter()
            r = self.client.embeddings.create(model=config.EMBED_MODEL, input=[texts[i] for i in todo])
            if len(todo) == 1:
                if len(INB_MS) > 500:
                    INB_MS.clear()
                INB_MS[keys[todo[0]]] = (time.perf_counter() - t0) * 1000
            v = np.array([d.embedding for d in r.data], dtype=np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            for j, i in enumerate(todo):
                out[i] = v[j]
                EMBED_CACHE.put(keys[i], v[j])
        return np.stack(out)

    def embed_one(self, text: str) -> np.ndarray:
        return self._embed([text])[0]

    # rapport(dict): demopanelen får veta när en sökning är klar och hur lång tid den tog (server.py)
    rapport = None

    def _rapportera(self, query: str, t0: float, t_rr: float | None, rr_ms: float | None, av: int, kand: int, valda: int):
        if self.rapport:
            nu = time.perf_counter()
            sok = ((t_rr or nu) - t0) * 1000 + INB_MS.get(_key(query), 0)
            self.rapport({"t": nu, "sok_ms": round(sok), "rr_ms": None if rr_ms is None else round(rr_ms),
                          "av": av, "kand": kand, "valda": valda})

    # ---------------- skriva ----------------
    def add(self, text: str, lager: str, person: str, kategori: str = "kunskap", sakerhet: float = 0.7,
            kalla: str = "", tema: str = "", *, vem_sa: str | None = None, kalla_fran: int | None = None,
            kalla_till: int | None = None, giltig_fran: str | None = None, om: list[str] | None = None,
            vec: np.ndarray | None = None) -> int:
        """Sparar ett faktum. Samma sak igen gör det säkrare (förstärkning). En rättelse stänger det den rättar.
        Inget språkmodellanrop här (verktyget kom_ihag körs mitt i ett svar); motsägelser löses i bakgrunden."""
        kategori = kategori if kategori in db.KATEGORIER else "kunskap"
        text = text.strip()
        vec = self.embed_one(text) if vec is None else vec
        rows = self.con.execute("SELECT id, text, embedding, sakerhet, kategori FROM minnen WHERE giltig_till IS NULL").fetchall()
        best = (0.0, None)
        if rows:
            mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            sims = mat @ vec
            i = int(np.argmax(sims))
            best = (float(sims[i]), rows[i])
        now = db.now()
        if best[1] is not None and best[0] >= DUPLICATE_SCORE and kategori != "rattelse" \
                and same_names(self.con, text, best[1]["text"]):
            # Samma sak igen: säkrare (DeerMems förstärkning), men aldrig över 0,99.
            self.con.execute("UPDATE minnen SET sakerhet = MIN(0.99, sakerhet + 0.08), uppdaterad = ?, "
                             "kalla_till = COALESCE(?, kalla_till) WHERE id = ?", (now, kalla_till, best[1]["id"]))
            self._link(best[1]["id"], om)
            self.con.commit()
            return best[1]["id"]
        cur = self.con.execute(
            "INSERT INTO minnen (text, lager, person, skapad, embedding, kategori, sakerhet, kalla, tema, giltig_fran, "
            "kalla_fran, kalla_till, vem_sa) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (text, lager, person, now, vec.astype(np.float32).tobytes(), kategori,
             float(max(0.95, sakerhet) if kategori == "rattelse" else sakerhet), kalla, tema, giltig_fran or now[:10],
             kalla_fran, kalla_till, vem_sa or person))
        new_id = cur.lastrowid
        if kategori == "rattelse" and best[1] is not None and best[0] >= CORRECTION_REPLACE:
            self.close(best[1]["id"], ersatt_av=new_id, commit=False)  # rättelsen ersätter det felaktiga
        self._link(new_id, (om or []) + [])
        self.con.commit()
        return new_id

    def _link(self, minne_id: int, om: list[str] | None):
        ids = [entiteter.resolve(self.con, n) for n in (om or [])]
        text = self.con.execute("SELECT text FROM minnen WHERE id = ?", (minne_id,)).fetchone()
        if text:
            ids += entiteter.mentions(self.con, text[0])  # kända namn i texten kopplas alltid
        entiteter.link(self.con, minne_id, [i for i in ids if i])

    def notera_krock(self, gammalt_id: int, nytt_id: int, commit: bool = False):
        """En motsägelse löstes (det nya ersatte det gamla). Sparas så att tvillingen kan fråga Robin vad som gäller,
        i stället för att bara skriva om tyst. Frågas högst en åt gången (twin._krock_fraga)."""
        self.con.execute("CREATE TABLE IF NOT EXISTS att_fraga (id INTEGER PRIMARY KEY, gammalt_id INTEGER, nytt_id INTEGER, "
                         "skapad TEXT NOT NULL, fragad TEXT)")
        self.con.execute("INSERT INTO att_fraga (gammalt_id, nytt_id, skapad) VALUES (?, ?, ?)", (gammalt_id, nytt_id, db.now()))
        if commit:
            self.con.commit()

    def close(self, memory_id: int, nar: str | None = None, ersatt_av: int | None = None, commit: bool = True):
        """Faktumet slutar gälla (raderas inte: historiken finns kvar för frågor om hur det var förut)."""
        self.con.execute("UPDATE minnen SET giltig_till = ?, ersatt_av = COALESCE(?, ersatt_av), uppdaterad = ? "
                         "WHERE id = ? AND giltig_till IS NULL", ((nar or db.now())[:10], ersatt_av, db.now(), memory_id))
        if commit:
            self.con.commit()

    # ---------------- läsa ----------------
    def _visible(self, listener: str, is_owner: bool, kategori: str | None = None, include_old: bool = False):
        where, args = [], []
        if not include_old:
            where.append("giltig_till IS NULL")
        if not is_owner:
            where.append("(lager = 'familj' OR (lager = 'person' AND person = ?))")
            args.append(listener)
        if kategori:
            where.append("kategori = ?")
            args.append(kategori)
        sql = f"SELECT {FIELDS} FROM minnen" + (" WHERE " + " AND ".join(where) if where else "")
        return self.con.execute(sql, args).fetchall()

    def _visible_mat(self, listener: str, is_owner: bool, kategori: str | None = None, include_old: bool = False):
        """Raderna + inbäddningsmatrisen, cachade. Att läsa alla minnen och stapla vektorerna tog 10-13 ms per sökning;
        nu bara när tabellen ändrats (signaturen: antal, högsta id, senaste ändring, antal gällande). Att en träff
        räknas upp (atkomster/senast_hamtad) ändrar inte signaturen."""
        sig = tuple(self.con.execute("SELECT COUNT(*), MAX(id), MAX(COALESCE(uppdaterad, skapad)), "
                                     "SUM(giltig_till IS NULL) FROM minnen").fetchone())
        key = (self.namn, listener if not is_owner else "*", is_owner, kategori, include_old)
        hit = _MAT_CACHE.get(key)
        if hit and hit[0] == sig:
            return hit[1], hit[2]
        rows = self._visible(listener, is_owner, kategori, include_old)
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]) if rows else None
        with _MAT_LOCK:
            _MAT_CACHE[key] = (sig, rows, mat)
            if len(_MAT_CACHE) > 32:
                _MAT_CACHE.pop(next(iter(_MAT_CACHE)))
        return rows, mat

    def _row(self, r, score=None) -> dict:
        d = {"id": r["id"], "text": r["text"], "lager": r["lager"], "person": r["person"],
             "datum": (r["giltig_fran"] or r["skapad"])[:10], "kategori": r["kategori"],
             "sakerhet": round(float(r["sakerhet"]), 2), "kalla": r["kalla"], "tema": r["tema"],
             "giltig_till": r["giltig_till"], "vem_sa": r["vem_sa"]}
        if score is not None:
            d["score"] = round(float(score), 3)
        return d

    def search(self, query: str, listener: str, is_owner: bool, k: int = config.MEMORY_TOP_K,
               min_score: float = config.MEMORY_MIN_SCORE, kategori: str | None = None, *,
               vec: np.ndarray | None = None, ents: list[int] | None = None, include_old: bool = False,
               budget_chars: int | None = None, track: bool = False, sortera: bool = True) -> list[dict]:
        rows, mat = self._visible_mat(listener, is_owner, kategori, include_old)
        if not rows:
            return []
        q = self.embed_one(query) if vec is None else vec
        t0, t_rr, rr_ms = time.perf_counter(), None, None
        cos = mat @ q
        n = len(rows)
        idx = {r["id"]: i for i, r in enumerate(rows)}
        # exakta ord: BM25 (negativt i SQLite, större belopp = bättre), normaliserat 0-1
        bm = np.zeros(n, dtype=np.float32)
        fq = _fts_query(query) if W["bm25"] else ""
        if fq:
            try:
                hits = dict(self.con.execute("SELECT rowid, -bm25(minnen_fts) FROM minnen_fts WHERE minnen_fts MATCH ?",
                                             (fq,)).fetchall())
            except Exception:
                hits = {}
            if hits:
                top = max(hits.values()) or 1.0
                for rid, s in hits.items():
                    if rid in idx:
                        bm[idx[rid]] = s / top
        # entiteter som nämns i frågan
        ent = np.zeros(n, dtype=np.float32)
        if ents and W["entitet"]:
            want = set(ents)
            for mid, es in entiteter.of_memories(self.con, list(idx)).items():
                if es & want:
                    ent[idx[mid]] = len(es & want) / len(want)
        today = datetime.now()

        def age_days(r):
            try:
                return max(0.0, (today - datetime.fromisoformat((r["giltig_fran"] or r["skapad"])[:10])).days)
            except ValueError:
                return 365.0
        rec = np.array([math.exp(-age_days(r) / 60) for r in rows], dtype=np.float32)
        conf = np.array([float(r["sakerhet"]) for r in rows], dtype=np.float32)
        use = np.array([min(1.0, math.log1p(r["atkomster"] or 0) / 3) for r in rows], dtype=np.float32)
        corr = np.array([1.0 if r["kategori"] == "rattelse" else 0.0 for r in rows], dtype=np.float32)
        old = np.array([1.0 if r["giltig_till"] else 0.0 for r in rows], dtype=np.float32)
        score = (cos + W["bm25"] * bm + W["entitet"] * ent + W["nyligen"] * rec + W["sakerhet"] * (conf - 0.7)
                 + W["anvand"] * use + W["rattelse"] * corr + W["gammal"] * old)
        ok = (cos >= min_score) | (bm >= 0.6) | ((ent > 0) & (cos >= min_score - 0.1))
        ordning = [int(i) for i in np.argsort(-score) if ok[i]]
        ce: dict[int, float] = {}
        if sortera and len(ordning) > 1:  # cross-encodern sorterar om de bästa (mätt: R@1 0,65 -> 0,72, ~15-25 ms)
            topp = ordning[:config.RERANK_N]
            t_rr = time.perf_counter()
            p = rerank(query, [rows[i]["text"] for i in topp])
            if p is not None:
                rr_ms = (time.perf_counter() - t_rr) * 1000
                ce = {topp[j]: float(p[j]) for j in range(len(topp))}
                ordning = [topp[j] for j in np.argsort(-np.array(p))] + ordning[config.RERANK_N:]
        chosen, used = [], 0
        for i in ordning:
            if any(float(mat[i] @ mat[j]) >= MMR_SIM for j in chosen):
                continue  # nästan samma sak som redan är med
            if budget_chars and chosen and used + len(rows[i]["text"]) > budget_chars:
                break
            chosen.append(i)
            used += len(rows[i]["text"])
            if len(chosen) >= k:
                break
        out = [self._row(rows[i], score[i]) for i in chosen]
        for m, i in zip(out, chosen):  # rerankerns poäng (logit), när den kördes
            if i in ce:
                m["ce"] = ce[i]
        self._rapportera(query, t0, t_rr, rr_ms, n, min(len(ordning), config.RERANK_N), len(out))
        if track and out:  # räknas i bakgrunden: en commit (diskskrivning) mitt i ett svar tog ~4 ms och låste tabellen
            ids = [m["id"] for m in out]
            if (uppskjutet := getattr(self, "uppskjutet", None)) is not None:  # svar i förväg: räknas om det används
                uppskjutet.append(lambda: _track_async(ids))
            else:
                _track_async(ids)
        return out

    def list(self, kategori: str | None = None, limit: int = 200, include_old: bool = False) -> list[dict]:
        where = [] if include_old else ["giltig_till IS NULL"]
        args: list = []
        if kategori:
            where.append("kategori = ?")
            args.append(kategori)
        sql = f"SELECT {FIELDS} FROM minnen" + (" WHERE " + " AND ".join(where) if where else "") + \
            " ORDER BY COALESCE(uppdaterad, skapad) DESC LIMIT ?"
        return [self._row(r) for r in self.con.execute(sql, args + [limit]).fetchall()]

    def counts(self) -> dict:
        out = {k: 0 for k in db.KATEGORIER}
        for r in self.con.execute("SELECT kategori, COUNT(*) n FROM minnen WHERE giltig_till IS NULL GROUP BY kategori"):
            out[r["kategori"]] = r["n"]
        out["alla"] = sum(out.values())
        out["stangda"] = self.con.execute("SELECT COUNT(*) FROM minnen WHERE giltig_till IS NOT NULL").fetchone()[0]
        return out

    def update(self, memory_id: int, text: str | None = None, kategori: str | None = None) -> bool:
        r = self.con.execute("SELECT text, kategori FROM minnen WHERE id = ?", (memory_id,)).fetchone()
        if not r:
            return False
        text = (text or r["text"]).strip()
        kategori = kategori if kategori in db.KATEGORIER else r["kategori"]
        vec = self.embed_one(text) if text != r["text"] else None
        if vec is not None:
            # Robin har rättat minnet själv: det är nu det säkraste som finns (ett fel i tolkningen, inte en ändring
            # i världen, så samma rad skrivs om i stället för att stängas).
            self.con.execute("UPDATE minnen SET text = ?, embedding = ?, kategori = ?, sakerhet = 0.99, kalla = ?, "
                             "uppdaterad = ? WHERE id = ?",
                             (text, vec.tobytes(), kategori, "rättat av Robin", db.now(), memory_id))
            self._link(memory_id, None)
        else:
            self.con.execute("UPDATE minnen SET kategori = ?, uppdaterad = ? WHERE id = ?", (kategori, db.now(), memory_id))
        self.con.commit()
        return True

    def forget(self, memory_id: int) -> bool:
        cur = self.con.execute("DELETE FROM minnen WHERE id = ?", (memory_id,))
        self.con.execute("DELETE FROM minne_entitet WHERE minne_id = ?", (memory_id,))
        self.con.commit()
        return cur.rowcount > 0
