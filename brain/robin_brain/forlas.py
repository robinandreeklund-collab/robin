"""Förinläsning: hjärnan läser bakgrunden medan personen fortfarande pratar (TWIN_FORLAS=1, bara FITQ-hjärnan).

När någon börjar prata läses det som inte beror på frågan (tiden, det viktigaste, förra samtalen) som ett första
<bakgrund>-block. Varje ny deltext från taligenkänningen lägger bara till sina nya rader i ett block efteråt (Robins idé
2026-12-09), så att allt som redan är inläst gäller, också när personen går vidare till något annat i samma mening.
Motorn sparar läget före varje </bakgrund (TF_CUT_TEXT, keep_cut), och det riktiga svaret fortsätter därifrån.

Inget svar skrivs i förväg. En skugga av tvillingen gör jobbet: egen skrivskyddad databasanslutning, inga repliker, inget
humör och ingen träffräkning. Stämmer något inte (annan historik, annan text) läser motorn bara allt som vanligt."""
import os
import re
import threading
import time

from . import config

PA = os.environ.get("TWIN_FORLAS", "0") == "1"
MAX_INAKTUELLT = 2500  # tecken ur deltexterna som den färdiga frågan inte behöver; mer än så och vi börjar om
MAX_ALDER_S = 20.0
VANTA_S = 0.25         # är motorn mitt i en inläsning när frågan är klar: vänta in den hellre än att läsa samma sak igen
DELAT = ("_senast", "_senast_t", "_hist_ankare", "_skapad", "kanal", "verktyg", "interview", "persona", "tavla_senast",
         "_halsa")


def _rader(ctx: str) -> list[str]:
    return [r for r in ctx.replace("<bakgrund>", "").replace("</bakgrund>", "").splitlines() if r.strip()]


def nytt_block(ctx: str, sedda: set[str]) -> str:
    """Raderna i ctx som inte redan står i ett tidigare block, med sin rubrik."""
    ut, rubrik = [], None
    for r in _rader(ctx):
        if r.endswith(":"):
            rubrik = r
        elif r not in sedda:
            if rubrik and r.startswith("- "):
                ut.append(rubrik)
            rubrik = None
            ut.append(r)
        elif not r.startswith("- "):
            rubrik = None
    return "<bakgrund>\n" + "\n".join(ut) + "\n</bakgrund>\n\n" if ut else ""


def hor_ihop(del_: str, hel: str) -> bool:
    a, b = (re.findall(r"\w+", t.lower()) for t in (del_, hel))
    return sum(o in set(b) for o in a) >= 0.5 * len(a)  # utan deltext (bara grunden): alltid


class Forlasare:
    def __init__(self, tvilling):
        self.tvilling, self.skugga = tvilling, None
        self.las, self.motor_ledig = threading.Lock(), threading.Event()
        self.motor_ledig.set()
        self.arbetar, self.vantar, self.omgang = False, None, 0
        self._rensa()

    def _rensa(self, sid=None, behall=0):
        """behall=1: grunden (blocket utan deltext) gäller även när meningen blev en annan."""
        self.sid, self.text, self.t = sid, "", self.t if behall else 0.0
        self.block = self.block[:behall] if behall else []

    def deltext(self, sid: str, text: str, sprak: str | None):
        """Från lyssningen. Bara den senaste texten räknas; en inläsning åt gången."""
        with self.las:
            self.vantar = (sid, text, sprak)
            if self.arbetar:
                return
            self.arbetar = True
        threading.Thread(target=self._kor, daemon=True, name="forlas").start()

    def _kor(self):
        while True:
            with self.las:
                jobb, self.vantar = self.vantar, None
                if jobb is None:
                    self.arbetar = False
                    return
                omgang = self.omgang
            try:
                self._las_in(omgang, *jobb)
            except Exception as e:  # noqa: BLE001 - utan förinläsning blir det som förut
                print("förinläsning:", type(e).__name__, e, flush=True)

    def _las_in(self, omgang, sid, text, sprak):
        from . import entiteter
        from .twin import SAMPLING, Twin, sprak_for_text
        if self.skugga is None:
            self.skugga = Twin(self.tvilling.listener, client=self.tvilling.client, save=False)
            self.skugga.skugga = True
            self.skugga.con.execute("PRAGMA query_only=ON")
        s = self.skugga
        for n in DELAT:
            if hasattr(self.tvilling, n):
                setattr(s, n, getattr(self.tvilling, n))
        s.tider = {}
        text = entiteter.correct(s.con, text) if text else ""
        s._sprak_nu = sprak if sprak in ("sv", "en", "de") else sprak_for_text(text)
        u = s._gather(text)
        ctx = s._context(u.memories, None, u.examples, False, u.eps, u.dagbok)  # skillen väljs på hela frågan
        system, historik = s._system_prompt(), s._history()
        with self.las:
            if omgang != self.omgang:  # frågan blev klar under tiden: svaret läser resten själv
                return
            if sid != self.sid:
                self._rensa(sid)
            elif self.text and not hor_ihop(self.text, text):
                self._rensa(sid, behall=1)
            nytt = nytt_block(ctx, self._sedda(self.block)) if self.block else ctx
            self.text, self.t = text, time.time()
            if not nytt:
                return
            block = self.block + [nytt]
            self.motor_ledig.clear()
        try:
            s.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=[{"role": "system", "content": system}, *historik,
                                                   {"role": "user", "content": "".join(block) + "."}],
                **s._tools_arg(), max_tokens=1, temperature=0, timeout=5,
                extra_body={"reasoning_effort": "none", "keep_cut": True, **SAMPLING})
            with self.las:
                if sid == self.sid:
                    self.block = block
        finally:
            self.motor_ledig.set()

    @staticmethod
    def _sedda(block: list[str]) -> set[str]:
        return {r for b in block for r in _rader(b)}

    def bygg_pa(self, ctx: str, text: str, behall: bool = False) -> tuple[str, dict]:
        """Det riktiga svarets bakgrund: de inlästa blocken och sedan bara det som saknas. Utan träff: ctx som den är."""
        t0 = time.perf_counter()
        with self.las:
            self.vantar = None
            self.omgang += 1
        self.motor_ledig.wait(VANTA_S)
        with self.las:
            block, del_, t = self.block, self.text, self.t
            if not behall:  # svar i förväg: pratar personen vidare behövs blocken igen
                self._rensa()
        info = {"forlas_vantan": time.perf_counter() - t0, "forlas_block": 0}
        if not block or time.time() - t > MAX_ALDER_S:
            return ctx, info
        behovs = set(_rader(ctx))
        for n in dict.fromkeys((len(block) if hor_ihop(del_, text) else 1, 1)):  # alla blocken, annars bara grunden
            sedda = self._sedda(block[:n])
            if sum(len(r) for r in sedda - behovs) <= MAX_INAKTUELLT:
                nytt = nytt_block(ctx, sedda)
                info.update(forlas_block=n, forlas_nya_tecken=len(nytt))
                return "".join(block[:n]) + nytt, info
        return ctx, info
