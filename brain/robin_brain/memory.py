"""Minne i lager: familj (alla), person (den det gäller + Robin), privat (bara Robin).

Embeddings görs av bge-m3 i LM Studio. Sökningen är en enkel cosinuslikhet i numpy, vilket räcker gott
för tusentals minnen. Vilka minnen en lyssnare får se avgörs här i koden, aldrig av modellen.
"""
import numpy as np

from . import config, db

DUPLICATE_SCORE = 0.93


class Memory:
    def __init__(self, con, client):
        self.con = con
        self.client = client

    def _embed(self, texts: list[str]) -> np.ndarray:
        r = self.client.embeddings.create(model=config.EMBED_MODEL, input=texts)
        v = np.array([d.embedding for d in r.data], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def add(self, text: str, lager: str, person: str) -> int:
        vec = self._embed([text])[0]
        # Samma sak sparas inte två gånger (modellen vill gärna "komma ihåg" det den redan vet).
        for r in self.con.execute("SELECT id, embedding FROM minnen").fetchall():
            if float(np.frombuffer(r["embedding"], dtype=np.float32) @ vec) >= DUPLICATE_SCORE:
                return r["id"]
        cur = self.con.execute(
            "INSERT INTO minnen (text, lager, person, skapad, embedding) VALUES (?, ?, ?, ?, ?)",
            (text, lager, person, db.now(), vec.tobytes()))
        self.con.commit()
        return cur.lastrowid

    def _visible(self, listener: str, is_owner: bool):
        if is_owner:
            return self.con.execute("SELECT id, text, lager, person, skapad, embedding FROM minnen").fetchall()
        return self.con.execute(
            "SELECT id, text, lager, person, skapad, embedding FROM minnen "
            "WHERE lager = 'familj' OR (lager = 'person' AND person = ?)", (listener,)).fetchall()

    def search(self, query: str, listener: str, is_owner: bool,
               k: int = config.MEMORY_TOP_K, min_score: float = config.MEMORY_MIN_SCORE) -> list[dict]:
        rows = self._visible(listener, is_owner)
        if not rows:
            return []
        q = self._embed([query])[0]
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = mat @ q
        best = np.argsort(-scores)[:k]
        return [{"id": rows[i]["id"], "text": rows[i]["text"], "lager": rows[i]["lager"],
                 "person": rows[i]["person"], "datum": rows[i]["skapad"][:10], "score": float(scores[i])}
                for i in best if scores[i] >= min_score]

    def forget(self, memory_id: int) -> bool:
        cur = self.con.execute("DELETE FROM minnen WHERE id = ?", (memory_id,))
        self.con.commit()
        return cur.rowcount > 0
