"""Minne i lager: familj (alla), person (den det gäller + Robin), privat (bara Robin).

Byggt efter DeerFlows DeerMem (se research/traning-av-tvillingen.md):
- varje minne har en **kategori** (db.KATEGORIER), en **säkerhet** 0-1, en **källa** och ett **tema**;
- samma sak två gånger gör minnet säkrare i stället för att dubblera det (förstärkning);
- **rättelser** ersätter det de rättar och väger tyngst i sökningen;
- **hybridsökning**: fulltext (FTS5/BM25, exakta ord och namn) ihop med bge-m3-vektorer (betydelse).

Vilka minnen en lyssnare får se avgörs här i koden, aldrig av modellen.
"""
import re

import numpy as np

from . import config, db

DUPLICATE_SCORE = 0.93
CORRECTION_REPLACE = 0.80   # en rättelse som liknar ett minne så här mycket ersätter det
FIELDS = "id, text, lager, person, skapad, embedding, kategori, sakerhet, kalla, tema"


def _fts_query(text: str) -> str:
    words = [w for w in re.findall(r"[\wåäöÅÄÖ]+", text.lower()) if len(w) > 2]
    return " OR ".join(f'"{w}"' for w in words[:12])


class Memory:
    def __init__(self, con, client):
        self.con = con
        self.client = client

    def _embed(self, texts: list[str]) -> np.ndarray:
        r = self.client.embeddings.create(model=config.EMBED_MODEL, input=texts)
        v = np.array([d.embedding for d in r.data], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def add(self, text: str, lager: str, person: str, kategori: str = "kunskap", sakerhet: float = 0.7,
            kalla: str = "", tema: str = "") -> int:
        kategori = kategori if kategori in db.KATEGORIER else "kunskap"
        vec = self._embed([text])[0]
        rows = self.con.execute("SELECT id, embedding, sakerhet, kategori FROM minnen").fetchall()
        sims = [(float(np.frombuffer(r["embedding"], dtype=np.float32) @ vec), r) for r in rows]
        best = max(sims, key=lambda x: x[0], default=(0.0, None))
        if kategori == "rattelse" and best[1] is not None and best[0] >= CORRECTION_REPLACE:
            # Rättelsen ersätter det felaktiga minnet (och behåller dess id, så att länkar håller).
            self.con.execute("UPDATE minnen SET text = ?, embedding = ?, kategori = 'rattelse', sakerhet = ?, "
                             "kalla = ?, uppdaterad = ? WHERE id = ?",
                             (text, vec.tobytes(), max(0.95, sakerhet), kalla, db.now(), best[1]["id"]))
            self.con.commit()
            return best[1]["id"]
        if best[1] is not None and best[0] >= DUPLICATE_SCORE:
            # Samma sak igen: säkrare (DeerMems förstärkning), men aldrig över 0,99.
            self.con.execute("UPDATE minnen SET sakerhet = MIN(0.99, sakerhet + 0.08), uppdaterad = ? WHERE id = ?",
                             (db.now(), best[1]["id"]))
            self.con.commit()
            return best[1]["id"]
        cur = self.con.execute(
            "INSERT INTO minnen (text, lager, person, skapad, embedding, kategori, sakerhet, kalla, tema) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (text, lager, person, db.now(), vec.tobytes(), kategori, float(sakerhet), kalla, tema))
        self.con.commit()
        return cur.lastrowid

    def _visible(self, listener: str, is_owner: bool, kategori: str | None = None):
        where, args = [], []
        if not is_owner:
            where.append("(lager = 'familj' OR (lager = 'person' AND person = ?))")
            args.append(listener)
        if kategori:
            where.append("kategori = ?")
            args.append(kategori)
        sql = f"SELECT {FIELDS} FROM minnen" + (" WHERE " + " AND ".join(where) if where else "")
        return self.con.execute(sql, args).fetchall()

    def _row(self, r, score=None) -> dict:
        d = {"id": r["id"], "text": r["text"], "lager": r["lager"], "person": r["person"],
             "datum": r["skapad"][:10], "kategori": r["kategori"], "sakerhet": round(float(r["sakerhet"]), 2),
             "kalla": r["kalla"], "tema": r["tema"]}
        if score is not None:
            d["score"] = round(float(score), 3)
        return d

    def search(self, query: str, listener: str, is_owner: bool, k: int = config.MEMORY_TOP_K,
               min_score: float = config.MEMORY_MIN_SCORE, kategori: str | None = None) -> list[dict]:
        rows = self._visible(listener, is_owner, kategori)
        if not rows:
            return []
        q = self._embed([query])[0]
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        cos = mat @ q
        # Fulltext: BM25 (negativt i SQLite, större belopp = bättre), normaliserat till 0-1 över träffarna.
        bm = np.zeros(len(rows), dtype=np.float32)
        fq = _fts_query(query)
        if fq:
            try:
                hits = dict(self.con.execute("SELECT rowid, -bm25(minnen_fts) FROM minnen_fts WHERE minnen_fts MATCH ?",
                                             (fq,)).fetchall())
            except Exception:
                hits = {}
            if hits:
                top = max(hits.values()) or 1.0
                idx = {r["id"]: i for i, r in enumerate(rows)}
                for rid, s in hits.items():
                    if rid in idx:
                        bm[idx[rid]] = s / top
        conf = np.array([float(r["sakerhet"]) for r in rows], dtype=np.float32)
        corr = np.array([0.05 if r["kategori"] == "rattelse" else 0.0 for r in rows], dtype=np.float32)
        score = cos + 0.15 * bm + 0.05 * (conf - 0.7) + corr
        best = np.argsort(-score)[:k]
        return [self._row(rows[i], score[i]) for i in best if cos[i] >= min_score or bm[i] >= 0.6]

    def list(self, kategori: str | None = None, limit: int = 200) -> list[dict]:
        sql = f"SELECT {FIELDS} FROM minnen" + (" WHERE kategori = ?" if kategori else "") + \
            " ORDER BY COALESCE(uppdaterad, skapad) DESC LIMIT ?"
        args = ([kategori] if kategori else []) + [limit]
        return [self._row(r) for r in self.con.execute(sql, args).fetchall()]

    def counts(self) -> dict:
        out = {k: 0 for k in db.KATEGORIER}
        for r in self.con.execute("SELECT kategori, COUNT(*) n FROM minnen GROUP BY kategori"):
            out[r["kategori"]] = r["n"]
        out["alla"] = sum(out.values())
        return out

    def update(self, memory_id: int, text: str | None = None, kategori: str | None = None) -> bool:
        r = self.con.execute("SELECT text, kategori FROM minnen WHERE id = ?", (memory_id,)).fetchone()
        if not r:
            return False
        text = (text or r["text"]).strip()
        kategori = kategori if kategori in db.KATEGORIER else r["kategori"]
        vec = self._embed([text])[0] if text != r["text"] else None
        if vec is not None:
            # Robin har rättat minnet själv: det är nu det säkraste som finns.
            self.con.execute("UPDATE minnen SET text = ?, embedding = ?, kategori = ?, sakerhet = 0.99, kalla = ?, "
                             "uppdaterad = ? WHERE id = ?",
                             (text, vec.tobytes(), kategori, "rättat av Robin", db.now(), memory_id))
        else:
            self.con.execute("UPDATE minnen SET kategori = ?, uppdaterad = ? WHERE id = ?", (kategori, db.now(), memory_id))
        self.con.commit()
        return True

    def forget(self, memory_id: int) -> bool:
        cur = self.con.execute("DELETE FROM minnen WHERE id = ?", (memory_id,))
        self.con.commit()
        return cur.rowcount > 0
