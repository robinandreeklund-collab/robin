"""Träningsrummets API (/traning, /api/traning/*, /api/minne, /api/ordbok, /api/skills, /api/likhet, /api/profil).

Hjärnans träningsdelar finns i brain/robin_brain/ (traning, komprimering, profil, skills, ordbok, likhet). Här:
HTTP-lagret, ljudet (inspelningar per humör blir röstprov och referensklipp till rösten) och bakgrundsjobben:
- minneskomprimering när det har varit tyst en stund efter ett samtal,
- ordboken och de riktiga exemplen (Pocket-inspelningarna skrivs ut en gång),
- profilen "vem jag är" en gång per dygn.
"""
import json
import os
import threading
import time
import urllib.request
import wave
from datetime import date, datetime, timedelta
from pathlib import Path

from openai import OpenAI
from robin_brain import bakgrund, config, db, episoder, komprimering, likhet, ordbok, profil, skills, somn, traning
from robin_brain import intervju
from robin_brain.memory import Memory

HERE = Path(__file__).resolve().parent
VOICE_DIR = HERE.parent / "voice"
SAMTAL = Path(os.environ.get("TWIN_SAMTAL", VOICE_DIR / "samtal"))            # andra mappar: bara för test
HUMOR_DIR = Path(os.environ.get("TWIN_HUMOR_DIR", VOICE_DIR / "ljud" / "humor"))
# Humör (skills.HUMOR) -> röstlägen i intervjun (intervju.VOICE), för att para ihop inspelningar och referensklipp.
HUMOR_KATEGORI = {"glad": ["glad"], "lugn": ["lugn_trostande"], "bestamd": ["bestamd"], "busig": ["skratt"],
                  "berattande": ["berattande"]}
STATUS = config.DATA / "traning" / "status.json"


class TrainingAPI:
    def __init__(self, ears, voice_url: str, identity_call, twin_factory):
        self.ears, self.voice_url, self.identity_call = ears, voice_url, identity_call
        self.client = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
        self.con = db.connect()
        self.memory = Memory(self.con, self.client)
        self.lock = threading.RLock()
        self.twin = twin_factory()  # Robins tvilling som inte sparar något (övningarna)
        self.likhet_kor = False
        threading.Thread(target=self._background, daemon=True).start()

    # ---------------- bakgrund ----------------
    def _status(self) -> dict:
        try:
            return json.loads(STATUS.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _set_status(self, **kv):
        st = {**self._status(), **kv}
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")

    def _background(self):
        time.sleep(20)  # låt servrarna starta först
        try:
            self._korpus()
            with self.lock:
                ordbok.build(self.con)
                ordbok.build_examples(self.con, self.memory)
        except Exception as e:
            print("träning (start):", e, flush=True)
        while True:
            try:
                self._tick()
            except Exception as e:
                print("träning:", e, flush=True)
            time.sleep(60)

    def _tick(self):
        # Minnets skrivväg (bakgrund.py): avslutade samtal (alla personer, även barnen) blir episoder och fakta, med
        # datum, entiteter, källa, och motsägelser som stänger gamla fakta. Aldrig medan någon pratar (45 s tystnad).
        last = self.con.execute("SELECT MAX(tid) FROM samtal").fetchone()[0]
        if last and (datetime.now() - datetime.fromisoformat(last)).total_seconds() > 45:
            with self.lock:
                r = bakgrund.efter_samtal(self.con, self.client, self.memory)
            for e in r["episodlista"]:
                print(f"minne: samtal med {e['person']}: {e['sammanfattning'][:120]}", flush=True)
            if r["fakta"] or r["stangda"]:
                print(f"minne: {r['fakta']} fakta, {r['stangda']} gamla stängda", flush=True)
                with self.lock:
                    ordbok.build(self.con)
                    ordbok.build_examples(self.con, self.memory)
        # Sömnen (somn.py): en gång per natt när ingen har pratat på en stund.
        if last and somn.dags(self.con, last):
            with self.lock:
                res = somn.kor(self.con, self.client, self.memory)
            print(f"minne: sömn klar: {res}", flush=True)
        st = self._status()
        if time.time() - st.get("profil", 0) > 24 * 3600 and self.con.execute("SELECT COUNT(*) FROM minnen").fetchone()[0]:
            with self.lock:
                changed = profil.update(self.con, self.client)
            self._set_status(profil=time.time())
            print(f"träning: profilen uppdaterad ({', '.join(changed) or 'inget nytt'})", flush=True)

    _korpus_lock = threading.Lock()

    def _korpus(self):
        """Robins Pocket-inspelningar som text, en gång (underlag för ordboken och exemplen)."""
        with self._korpus_lock:
            self._korpus_once()

    def _korpus_once(self):
        out = config.DATA / "korpus"
        out.mkdir(parents=True, exist_ok=True)
        for mp3 in sorted((VOICE_DIR / "ljud").glob("*.mp3")):
            txt = out / (mp3.stem + ".txt")
            if not txt.exists():
                t0 = time.time()
                txt.write_text(self.ears.hear(mp3.read_bytes()), encoding="utf-8")
                print(f"träning: skrev ut {mp3.name} på {time.time() - t0:.0f} s", flush=True)

    # ---------------- ljud ----------------
    def _save_recording(self, wav: bytes, kategori: str, text: str, humor: str = "") -> Path:
        day = SAMTAL / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = day / time.strftime("%H%M%S")
        stem.with_suffix(".wav").write_bytes(wav)
        stem.with_suffix(".txt").write_text(text, encoding="utf-8")
        stem.with_suffix(".json").write_text(json.dumps(
            {"kategori": kategori, "text": text, "tid": time.strftime("%Y-%m-%d %H:%M:%S"), "kalla": "träningsrummet",
             "humor": humor}, ensure_ascii=False), encoding="utf-8")
        return stem.with_suffix(".wav")

    def rebuild_humor(self, humor: str) -> float:
        """Referensklipp för ett humör av Robins inspelningar i det läget (max 15 s, minst 6 s)."""
        cats = HUMOR_KATEGORI.get(humor, [])
        clips = []
        for meta in sorted(SAMTAL.glob("*/*.json"), reverse=True):
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                continue
            if m.get("kategori") in cats or m.get("humor") == humor:
                clips.append(meta.with_suffix(".wav"))
        frames, rate, total = [], None, 0.0
        for c in clips:
            try:
                with wave.open(str(c)) as w:
                    if rate is None:
                        rate = w.getframerate()
                    if w.getframerate() != rate or w.getnchannels() != 1:
                        continue
                    data = w.readframes(w.getnframes())
            except Exception:
                continue
            frames.append(data)
            total += len(data) / 2 / rate
            if total >= 15:
                break
        if total < 6:
            return total
        HUMOR_DIR.mkdir(parents=True, exist_ok=True)
        with wave.open(str(HUMOR_DIR / f"{humor}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"".join(frames)[: int(15 * rate) * 2])
        try:
            urllib.request.urlopen(urllib.request.Request(self.voice_url + "/reload_humor", data=b"", method="POST"), timeout=5)
        except Exception:
            pass
        return total

    def humor_status(self) -> dict:
        secs = intervju.voice_seconds()
        return {h: {"sekunder": round(sum(secs.get(k, 0) for k in cats)), "klipp": (HUMOR_DIR / f"{h}.wav").exists()}
                for h, cats in HUMOR_KATEGORI.items()}

    def voice_score(self) -> float | None:
        req = urllib.request.Request(self.voice_url + "/say", data="Hej, nu kör vi. Hur har du haft det idag?".encode(), method="POST")
        wav = urllib.request.urlopen(req, timeout=60).read()
        r = self.identity_call("/identify_voice", wav) or {}
        return r.get("robin")

    # ---------------- översikt ----------------
    def overview(self) -> dict:
        with self.lock:
            prog = traning.progress(self.con)
            hist = likhet.history(self.con, 2)
            recent = self.memory.list(limit=5)
            days = {r[0][:10] for r in self.con.execute("SELECT besvarad FROM traning WHERE besvarad IS NOT NULL")}
            counts = self.memory.counts()
        streak, d = 0, date.today()
        while d.isoformat() in days:
            streak, d = streak + 1, d - timedelta(days=1)
        teman = [{"slug": k, "titel": v[0], "beskrivning": v[1], "lager": v[2], **prog[k]} for k, v in traning.TEMAN.items()]
        latest = hist[0] if hist else None
        weak_layer = None
        if latest:
            vals = {k: v["varde"] for k, v in latest["lager"].items() if v["varde"] is not None}
            weak_layer = min(vals, key=vals.get) if vals else None
        LAYER_THEME = {"fakta": "Fakta", "asikter": "Åsikter", "stil": "Tankestil", "beteende": "Beteende", "sprak": "Språk"}
        pool = [t for t in teman if weak_layer and t["lager"] == LAYER_THEME.get(weak_layer)] or teman
        rec = min(pool, key=lambda t: t["procent"])
        low = sorted(teman, key=lambda t: t["procent"])
        uppdrag = [{"text": f"Berätta fritt om {low[0]['titel'].lower()}", "tema": low[0]["slug"], "ovning": "beratta"},
                   {"text": f"Rätta 3 svar om {low[1]['titel'].lower()}", "tema": low[1]["slug"], "ovning": "ratta"},
                   {"text": "Säg något med känsla (röstprov)", "tema": low[2]["slug"], "ovning": "kansla"}]
        return {"teman": teman, "rekommenderat": rec, "svagaste_lager": weak_layer, "likhet": latest,
                "forra": hist[1] if len(hist) > 1 else None, "senast": recent, "dagar_i_rad": streak,
                "uppdrag": uppdrag, "rost": intervju.status(self.con), "humor": self.humor_status(), "minnen": counts}

    # ---------------- HTTP ----------------
    def get(self, path: str, q: dict):
        one = lambda k, d="": q.get(k, [d])[0]  # noqa: E731
        if path == "/api/traning/oversikt":
            return self.overview()
        if path == "/api/traning/tema":
            slug = one("slug")
            if slug not in traning.TEMAN:
                return 404, {"fel": "okänt tema"}
            with self.lock:
                facts = traning.theme_facts(self.con, slug)
                prog = traning.progress(self.con)[slug]
                last = [dict(r) for r in self.con.execute(
                    "SELECT id, ovning, fraga, robin, val, larde, besvarad FROM traning WHERE tema = ? AND besvarad IS NOT NULL "
                    "ORDER BY id DESC LIMIT 6", (slug,))]
            t = traning.TEMAN[slug]
            return {"slug": slug, "titel": t[0], "beskrivning": t[1], "lager": t[2], **prog, "minnen_lista": facts,
                    "senaste": last}
        if path == "/api/traning/luckor":
            with self.lock:
                return {"saknas": traning.gaps(self.con, self.client, one("slug"))}
        if path == "/api/minne":
            kat = one("kategori") or None
            with self.lock:
                items = self.memory.search(one("q"), "robin", True, k=60, min_score=0.3, kategori=kat) if one("q") \
                    else self.memory.list(kat, 200)
                return {"minnen": items, "antal": self.memory.counts(), "profil": profil.get(self.con)}
        if path == "/api/ordbok":
            with self.lock:
                return {"fraser": ordbok.listing(self.con), "jamforelse": ordbok.compare(self.con),
                        "nasta": ordbok.next_question(self.con)}
        if path == "/api/skills":
            return {"skills": list(skills.load_all().values()), "humor": skills.HUMOR, "humor_status": self.humor_status()}
        if path == "/api/likhet":
            with self.lock:
                return {"historik": likhet.history(self.con), "kor": self.likhet_kor}
        return None

    def post(self, path: str, q: dict, body: bytes):
        one = lambda k, d="": q.get(k, [d])[0]  # noqa: E731
        if path == "/api/traning/rost":  # inspelning från övningarna Med känsla och Berätta fritt
            item_id, humor = int(one("id", "0") or 0), one("humor")
            text = self.ears.hear(body)
            row = self.con.execute("SELECT ovning FROM traning WHERE id = ?", (item_id,)).fetchone()
            ovning = row["ovning"] if row else "kansla"
            kategori = (HUMOR_KATEGORI.get(humor, ["vardagligt"])[0] if ovning == "kansla"
                        else "berattande" if ovning == "beratta" else "vardagligt")
            self._save_recording(body, kategori, text, humor)
            res = {"text": text}
            with self.lock:
                if item_id:
                    res.update(traning.answer(self.con, self.client, self.memory, item_id, text,
                                              "inspelad" if ovning == "kansla" else ""))
            if ovning == "kansla" and humor:
                res["humor_sekunder"] = round(self.rebuild_humor(humor), 1)
            elif ovning == "beratta":
                self.rebuild_humor("berattande")
            return res
        data = json.loads(body or b"{}")
        if path == "/api/traning/ovning":
            with self.lock:
                return traning.new_item(self.con, self.client, self.twin, data["tema"], data["ovning"])
        if path == "/api/traning/svar":
            with self.lock:
                return traning.answer(self.con, self.client, self.memory, int(data["id"]), data.get("svar", ""),
                                      data.get("val", ""))
        if path == "/api/traning/export":
            with self.lock:
                return traning.export(self.con)
        if path == "/api/traning/komprimera":
            with self.lock:
                return komprimering.run(self.con, self.client, self.memory, min_user_lines=1)
        if path == "/api/minne/andra":
            with self.lock:
                return {"ok": self.memory.update(int(data["id"]), data.get("text"), data.get("kategori"))}
        if path == "/api/minne/glom":
            with self.lock:
                return {"ok": self.memory.forget(int(data["id"]))}
        if path == "/api/minne/ny":
            with self.lock:
                return {"id": self.memory.add(data["text"], data.get("lager", "familj"), "robin",
                                              data.get("kategori", "kunskap"), 0.99, "skrivet av Robin", data.get("tema", ""))}
        if path == "/api/profil/uppdatera":
            with self.lock:
                changed = profil.update(self.con, self.client)
            self._set_status(profil=time.time())
            return {"andrat": changed, "profil": profil.get(self.con)}
        if path == "/api/ordbok/status":
            with self.lock:
                ordbok.set_status(self.con, data["fras"], data["status"])
            return {"ok": True}
        if path == "/api/ordbok/ny":
            with self.lock:
                ordbok.add(self.con, data["fras"])
            return {"ok": True}
        if path == "/api/ordbok/bygg":
            self._korpus()
            with self.lock:
                r = ordbok.build(self.con)
                r["exempel"] = ordbok.build_examples(self.con, self.memory)
            return r
        if path == "/api/skills/spara":
            return {"skill": skills.save(data["slug"], data)}
        if path == "/api/skills/forbattra":
            with self.lock:
                return {"skill": skills.improve(self.con, self.client, data["slug"])}
        if path == "/api/skills/fran_tema":
            t = traning.TEMAN[data["tema"]]
            with self.lock:
                return {"skill": skills.from_theme(self.con, self.client, data["tema"], t[0], t[1])}
        if path == "/api/likhet/kor":
            if self.likhet_kor:
                return {"kor": True}
            self.likhet_kor = True

            def job():
                try:
                    with self.lock:
                        likhet.run(self.con, self.client, self.twin, self.voice_score)
                except Exception as e:
                    print("likhet:", e, flush=True)
                finally:
                    self.likhet_kor = False
            threading.Thread(target=job, daemon=True).start()
            return {"kor": True}
        return None
