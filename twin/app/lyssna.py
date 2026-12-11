"""Lyssna som i Crewlos diktering (crewlo-l8/platform/src/platform/speech/), anpassat för samtal.

Förut avgjorde webbläsaren själv att man slutat prata efter 0,7-0,9 s låg ljudnivå, och skickade hela yttrandet. Den
som tänkte efter mitt i en mening fick den delad ("Men i grund och botten är ju..." blev en egen replik). Nu:

- Webbläsaren strömmar ljudet (PCM16, 48 kHz) i bitar om ca 0,2 s till /api/listen så fort den hör något.
- **Silero VAD** (följer med faster-whisper) avgör vad som är tal och hur lång tystnaden efter talet är, i stället
  för en ljudnivå. Bara brus (ingen tal-del) kastas.
- **Löpande tolkning** med KB-Whisper medan man pratar (var 0,9 s nytt tal, och direkt när en paus börjar), så att
  texten redan är klar när pausen är lång nog: ingen väntan på tal till text efteråt.
- **Slutet avgörs av både tystnad och text:** 0,6 s tystnad räcker om meningen ser färdig ut, men slutar den mitt i
  ("...", "och", "men", "är ju", ett kommatecken) väntar den 1,6 s.
- Det whisper hittar på i tystnad ("Tack för att ni tittade", "Textning ...") räknas som tystnad (Crewlos lista).
- **refine():** fyllnadsljud bort, dubbla ord en gång, och självrättningar ("40, nej förlåt, 50" blir "50"); port av
  Crewlos refine.ts.
"""
import io
import math
import os
import re
import threading
import time
import types
import wave

import numpy as np

import turslut

SR_ASR = 16000
STEP_S = 0.9            # nytt tal innan det tolkas om
PAUSE_MS = 600          # tystnad som avslutar en färdig mening
LONG_MS = 1600          # tystnad som avslutar en mening som slutar mitt i
FRAGA_MS = 450          # tystnad som räcker när tolkningen redan slutar med frågetecken (en färdig fråga)
SMART_MS = 200          # engelska/tyska: räcker när texten ser färdig ut OCH Smart Turn hör ett avslut (turslut.py)
# Efter ett påstående (punkt) väntas lite längre än efter en fråga: med ljudet i bitar om 64 ms (förut 256) gäller
# gränsen exakt, och pausen mellan två meningar i samma tur ("Okay, company policy before we continue. Can you see
# this?") räckte då för att han skulle börja svara mitt i (repetition 13).
SMART_PUNKT_MS = 450
SMART_PUNKT_SV_MS = 300  # svenska: egen modell tränad på Robins hela turer; 450 gav median 325 ms mot 295 (mat_turslut)
SMART_P = 0.9
SMART_P_SV = 0.95       # svenska (egen Smart Turn, twin/turslut_sv/trana.py): 2 % falska slut, 64 % av turerna efter 200 ms
LAS_MIN_S = 4.0         # så mycket olåst ljud före en paus innan det låses
LAS_KVAR_S = 1.5        # så mycket ljud lämnas alltid olåst före slutet (Whisper kan ändra sig om det sista)
PAUS_START_S = 0.10     # så lång tystnad innan pausens tolkning startar (var 0,25 s; tolkningen är flaskhalsen)
MAX_S = 25.0            # längsta yttrande
NOISE_S = 3.0           # så länge utan tal innan det räknas som brus
IDLE_S = 30.0           # sessioner som inte hörts av på så länge tas bort

# ---------------- text ----------------
HALLUCINATIONS = {
    "tack", "tack för att ni tittade", "tack för att du tittade", "tack för att ni lyssnade",
    "tack för att du lyssnade", "textning", "textning stina hedin", "svensktextning",
    "undertexter från amara.org-gemenskapen", "undertexter av amara.org", "musik", "skratt", "applåder",
}


# Whispers textningsfraser i tystnad, även när de hängs på riktigt tal ("Kan du visa två tredjedelar? Tack. Textning:
# VSI OrdKedjan 2021 www.vsi-stockholm.se", mattedemon 2026-12-03): de meningarna stryks.
TEXTNING = re.compile(r"(textning|undertext|svensk medietext|www\.|\.se\b|\.com\b|iyuno|text:|översättning:|tack för att "
                      r"(ni|du) (tittade|lyssnade)|prenumerera|sdi media|btistudios)", re.I)


def rensa(text: str) -> str:
    """Stryker meningar med textningsfraser; en ensam "Tack." efter en sådan fras går samma väg."""
    meningar = re.split(r"(?<=[.!?…])\s+", text.strip())
    ut, forra_skrap = [], False
    for m in meningar:
        if TEXTNING.search(m):
            forra_skrap = True
            while ut and re.fullmatch(r"(tack|tack så mycket)[.!]?", ut[-1].strip(), re.I):
                ut.pop()
            continue
        ut.append(m)
    return " ".join(ut).strip()


def is_hallucination(text: str) -> bool:
    plain = re.sub(r"\s+", " ", re.sub(r"[.!?,…\[\]()♪*-]", " ", text.lower())).strip()
    return plain == "" or plain in HALLUCINATIONS


# Ord som en mening sällan slutar på: kommer de sist har personen troligen bara pausat.
OPEN_ENDINGS = {
    "och", "men", "eller", "att", "som", "så", "för", "när", "om", "är", "ju", "typ", "alltså", "liksom", "den",
    "det", "en", "ett", "i", "på", "med", "till", "av", "från", "jag", "vi", "du", "han", "hon", "dom", "de", "ska",
    "kan", "vill", "har", "var", "inte", "eftersom", "fast", "utan", "då", "sen", "också", "mitt", "min", "mina",
    "din", "vår", "lite", "mer", "väldigt", "ganska", "kanske", "nog", "ba", "bara", "eh", "öh", "ehm", "hmm",
}


# Bindeord: en mening som slutar så är inte klar, även om whisper satt en punkt efter.
JOINERS = {"och", "men", "eller", "att", "som", "för", "eftersom", "så", "om", "när", "utan", "fast", "typ", "alltså"}


def looks_unfinished(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if t.endswith(("...", "…", ",", "-", ";", ":")):
        return True
    if t.endswith(("?", "!")):  # "Hur gammal är du då?" är klar fast den slutar på "då"
        return False
    last = re.sub(r"[^\wåäöÅÄÖ]", "", t.split()[-1].lower())
    if t.endswith("."):
        return last in JOINERS
    return last in OPEN_ENDINGS


# --- refine: port av crewlo-l8 speech/refine.ts ---
MARKERS = ["nej förlåt", "nej vänta", "nej jag menar", "förlåt jag menar", "jag menar", "eller nej",
           "eller rättare sagt", "rättare sagt", "rättelse", "förlåt"]
STRONG = {"nej förlåt", "nej vänta", "nej jag menar", "förlåt jag menar", "eller nej", "rättare sagt", "rättelse",
          "förlåt"}
FILLERS = {"eh", "ehm", "öh", "öhm", "äh", "ähm", "hm", "hmm", "mm", "mmm"}
MAX_REPAIR, NEAR = 8, 3


def _norm(w: str) -> str:
    return re.sub(r"[.,!?;:]+$", "", w.lower())


def _tidy(words):
    out = []
    for w in words:
        if _norm(w) in FILLERS:
            if w.endswith(",") and out and not re.search(r"[,.!?]$", out[-1]):
                out[-1] += ","
            continue
        if out and _norm(out[-1]) == _norm(w) and re.fullmatch(r"[^\W\d_]+", _norm(w)):
            out[-1] = w
            continue
        out.append(w)
    return out


def _repair_start(before, correction):
    window = max(0, len(before) - MAX_REPAIR)
    near = max(window, len(before) - NEAR)
    for k in range(min(3, len(correction))):
        word = _norm(correction[k])
        for i in range(len(before) - 1, near - 1, -1):
            if _norm(before[i]) == word and i - k >= window:
                return i - k
    return max(0, len(before) - 1)


def _marker_at(words, at):
    for m in MARKERS:
        parts = m.split(" ")
        if all(at + k < len(words) and _norm(words[at + k]) == p for k, p in enumerate(parts)):
            return len(parts)
    return 0


def _repair_marker(words, at):
    n = _marker_at(words, at)
    if n == 0:
        return 0
    if n == 1 and not re.search(r"[,.!?]$", words[at]):
        return 0
    if not re.search(r"[.!?]$", words[at - 1]):
        return n
    return n if " ".join(_norm(w) for w in words[at:at + n]) in STRONG else 0


def _correction_end(words, start):
    for i in range(start, len(words)):
        if re.search(r"[.!?]$", words[i]):
            return i + 1
    return len(words)


def _case_like(correction, replaced):
    if not correction or replaced is None or _norm(correction[0]) != _norm(replaced):
        return list(correction)
    first = correction[0]
    return [re.sub(r"[,;:.!?]$", "", replaced) + first[len(_norm(first)):], *correction[1:]]


def _repair(words):
    out = list(words)
    at = 1
    while at < len(out):
        n = _repair_marker(out, at)
        if n:
            end = _correction_end(out, at + n)
            correction = [re.sub(r"^,", "", w) for w in out[at + n:end]]
            if correction:
                before = [re.sub(r"[,;:.!?]$", "", w) if i == at - 1 else w for i, w in enumerate(out[:at])]
                start = _repair_start(before, correction)
                out = [*before[:start], *_case_like(correction, before[start] if start < len(before) else None),
                       *out[end:]]
                at = start + 1
                continue
        at += 1
    return out


def refine(spoken: str) -> str:
    words = [w for w in re.sub(r"\s+", " ", spoken).strip().split(" ") if w]
    text = re.sub(r"\s+([,.!?])", r"\1", " ".join(_repair(_tidy(words)))).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if re.search(r"[.!?…]$", text) else text + "."


# ---------------- lyssnarsessioner ----------------
class _Lopande:
    """Silero för ett ljud som växer. Svarar som SileroVADModel på hela ljudet, men räknar bara de nya fönstren: modellens
    minne sparas. De två sista fönstren räknas om nästa gång: det sista är utfyllt med nollor, och i det näst sista kan
    omsamplingens sista prov ändras när mer ljud kommer."""
    F, K = 512, 64  # fönster och sammanhang (prov i 16 kHz)

    def __init__(self, modell):
        self.sess, self.n = modell.session, 0
        self.h = self.c = np.zeros((1, 1, 128), np.float32)
        self.p = np.zeros(0, np.float32)

    def _fonster(self, a, i, j):
        x = np.zeros((j - i, self.K + self.F), np.float32)
        x[:, self.K:] = a[i * self.F:j * self.F].reshape(-1, self.F)
        if i:
            x[0, :self.K] = a[i * self.F - self.K:i * self.F]
        x[1:, :self.K] = x[:-1, -self.K:]
        return x

    def __call__(self, a):
        antal = len(a) // self.F
        if antal - 2 > self.n:
            p, self.h, self.c = self.sess.run(None, {"input": self._fonster(a, self.n, antal - 2), "h": self.h, "c": self.c})
            self.p, self.n = np.concatenate([self.p, p]), antal - 2
        x = self._fonster(a, self.n, antal)
        x[-1, -self.K:] = 0  # som i faster-whisper, där sista fönstrets slut nollas
        return np.concatenate([self.p, self.sess.run(None, {"input": x, "h": self.h, "c": self.c})[0]])


def _vad():
    """Röstdetektor för ett yttrande: anropas med hela ljudet hittills, som bara får växa."""
    from faster_whisper import vad as v
    opts = v.VadOptions(threshold=0.5, min_silence_duration_ms=int(PAUS_START_S * 1000), speech_pad_ms=60, min_speech_duration_ms=120)
    lopande = _Lopande(v.get_vad_model())
    # faster-whispers egen regel för tal och paus, men med den löpande modellen
    g = v.get_speech_timestamps
    f = types.FunctionType(g.__code__, {**g.__globals__, "get_vad_model": lambda: lopande}, g.__name__, g.__defaults__, g.__closure__)
    return lambda a: f(a, opts)


class _Omsampling:
    """resample_poly för ett ljud som växer: samma prov som för hela ljudet, men bara slutet räknas om."""

    def __init__(self, sr: int):
        g = math.gcd(sr, SR_ASR)
        self.upp, self.ner = SR_ASR // g, sr // g
        self.kant = -(-10 * max(self.upp, self.ner) // self.upp) + 1  # filtrets halva längd i inprov
        self.svans, self.bas = np.zeros(0, np.float32), 0              # inprov från bas (jämnt delbart med ner)
        self.ut = np.zeros(0, np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.upp == self.ner:
            self.ut = np.concatenate([self.ut, x])
            return self.ut
        from scipy.signal import resample_poly
        self.svans = np.concatenate([self.svans, x])
        y = resample_poly(self.svans, self.upp, self.ner).astype(np.float32)
        hoppa = -(-self.kant * self.upp // self.ner) if self.bas else 0  # början saknar ljudet före
        self.ut = np.concatenate([self.ut[:self.bas // self.ner * self.upp + hoppa], y[hoppa:]])
        ny = max(0, (len(self.svans) - 2 * self.kant) // self.ner - 1) * self.ner
        self.svans, self.bas = self.svans[ny:], self.bas + ny
        return self.ut


# TWIN_SNABB=1: kortare turslut på svenska efter hela frågor (hel_fraga). Röstdetektorns tystnad börjar ~95 ms efter att ljudet
# tystnat. Mätt på Robins riktiga repliker utan våra egna uppspelningar (twin/turslut_sv/mat_pauser.py, 2026-12-10): 95 hela
# frågor klara 96 ms efter talet i median, och Smart Turn ändrade inget beslut där. Den (~30 ms) körs därför inte efter frågor.
SNABB = os.environ.get("TWIN_SNABB", "0") == "1"
SNABB_FRAGA = 64         # hel fråga eller uppmaning
SNABB_HALSNING = 600     # bara "Hej!", "Ja.", "Robin?": det kommer nästan alltid mer
HALSNING = re.compile(r"^\W*((hej|hallå|tja|tjena|hejsan|okej|ok|ja|jo|nej|du|robin|hello|hi)\b\W*)+$", re.I)
UPPMANING = re.compile(r"^(kan du|förklara|berätta|visa|läs|spela|släck|tänd|sätt på|stäng av|ge mig|hjälp mig)\b", re.I)


def hel_fraga(text: str) -> bool:
    """Sista meningen är en hel fråga (minst fyra ord) eller en uppmaning (minst tre). I Robins inspelningar kom nästan
    aldrig fler ord efter en sådan; pauserna mitt i en tur kommer efter "Hej!", påståenden och korta frågor."""
    sista = re.split(r"(?<=[.!?])\s+", text.strip())[-1]
    n = len(re.findall(r"\w+", sista))
    return (sista.endswith("?") and n >= 4) or (sista.endswith((".", "!")) and n >= 3 and bool(UPPMANING.match(sista)))


STROM_STEG_S = float(os.environ.get("TWIN_STROM_STEG", "0.2"))     # strömmande taltolk: nytt tal innan ett nytt pass (ett pass tar ~35 ms)
STROM_SPRAK_S = (0.7, 1.5, 2.5)  # så mycket tal innan språket kontrolleras (igen); efter det sista gäller det


class Session:
    def __init__(self, sid: str, sr: int, transcribe, transcribe_segs=None, ears=None):
        self.sid, self.sr, self.transcribe = sid, sr, transcribe
        # Strömmande taltolk (twin/asr/kb_strom.py): hela yttrandet tolkas om var 0,2 s medan man pratar och direkt när
        # en paus börjar. Den kan bara svenska: språket avgörs i en egen tråd (_kolla_sprak), och hör den engelska eller
        # tyska går resten av yttrandet den gamla vägen.
        self.ears = ears if ears is not None and ears.strom_finns() else None
        self.sprak_steg, self.sprak_busy, self.sprak_koll_s = 0, False, 0.0
        # Låst text: i långa turer tolkades hela yttrandet om vid varje pass (svenska: 350-680 ms för sluttolkningen av
        # 8-12 s tal). Medan talet pågår tolkas ljudet fram till den senaste pausen i ett eget pass och låses
        # (_run_las); sedan tolkas bara det som sagts efter den (LAS_MIN_S, LAS_KVAR_S).
        self.transcribe_segs = transcribe_segs
        self.las_text, self.las_idx = "", 0
        self.raw: list[np.ndarray] = []      # int16 i mikrofonens takt (sparas för röstträning)
        self.n_raw = 0
        self.a16 = np.zeros(0, np.float32)
        self.speech: list[dict] = []
        self.text, self.text_upto, self.busy = "", 0, False
        self.final, self.closed = False, False
        self.lock = threading.Lock()
        self.t0 = self.seen = time.time()
        self.vad, self.omsampla = _vad(), _Omsampling(sr)
        self.marks: dict[str, float] = {}

    # ljud in
    def add(self, pcm: bytes, final: bool) -> dict:
        with self.lock:
            self.seen = time.time()
            if pcm:
                x = np.frombuffer(pcm, "<i2").copy()
                self.raw.append(x)
                self.n_raw += len(x)
                self.a16 = self.omsampla(x.astype(np.float32) / 32768)
                self.speech = self.vad(self.a16)
            self.final = self.final or final
            self._maybe_transcribe()
            # Pausens tolkning pågår redan: vänta en kort stund på den (högst 0,25 s) i stället för att svara "lyssnar"
            # och låta turen bli klar först med nästa ljudbit 0,2 s senare.
            vanta = ((self.busy or self.sprak_busy) and self.speech and len(self.a16) - self._speech_end() >= int(PAUS_START_S * SR_ASR))
            klar = self._klar = threading.Event() if vanta else None
        if klar is not None:
            klar.wait(0.25)
        with self.lock:
            return self._status()

    def _speech_end(self) -> int:
        return self.speech[-1]["end"] if self.speech else 0

    def _kolla_sprak(self, audio, sista: bool):
        try:
            lang = self.ears.sprak_for_last(audio)
        except Exception as e:  # noqa: BLE001
            print("lyssna: språkvalet misslyckades:", e, flush=True)
            lang = "sv"
        with self.lock:
            self.lang, self.sprak_busy, self.sprak_koll_s = lang, False, len(audio) / SR_ASR
            if sista:
                self.lang_lock = lang
            if lang != "sv":  # engelska eller tyska: den flerspråkiga modellen tar över yttrandet
                self.ears, self.text, self.text_upto, self.lang_lock = None, "", 0, lang
            if getattr(self, "_klar", None) and not self.busy:
                self._klar.set()
            self._maybe_transcribe()

    def _sprak_klart(self) -> bool:
        return self.ears is None or getattr(self, "sprak", "auto") != "auto" or self.sprak_koll_s > 0  # låst språk: ingen koll att vänta på

    def _maybe_strom(self):
        n, end = len(self.a16), self._speech_end()
        start = max(0, self.speech[0]["start"] - int(0.3 * SR_ASR))
        tal_s = (end - self.speech[0]["start"]) / SR_ASR
        paus = n - end > 0
        if getattr(self, "sprak", "auto") == "auto" and not self.sprak_busy and not getattr(self, "lang_lock", None):
            grans = STROM_SPRAK_S[min(self.sprak_steg, len(STROM_SPRAK_S) - 1)]
            if tal_s >= grans or ((paus or self.final) and self.sprak_koll_s == 0):
                self.sprak_busy = True
                if tal_s >= grans:
                    self.sprak_steg += 1
                threading.Thread(target=self._kolla_sprak, args=(self.a16[start:n].copy(), tal_s >= STROM_SPRAK_S[-1]),
                                 daemon=True).start()
        if not self.busy and (end - self.text_upto >= STROM_STEG_S * SR_ASR or (paus and self.text_upto < end)
                              or (self.final and self.text_upto < n)):
            self.busy = True
            threading.Thread(target=self._run_strom, args=(self.a16[start:n].copy(), n), daemon=True).start()

    def _run_strom(self, audio, upto):
        t = time.perf_counter()
        text = self.ears.strom(audio, self.sid) if self.ears else None
        with self.lock:
            self.busy = False
            if self.ears is None:  # ett annat språk hördes under tiden
                pass
            elif text is None:  # taltolken svarar inte: den gamla vägen
                self.ears = None
            else:
                self.text, self.text_upto = rensa(text), upto
                self.lang = getattr(self, "lang", None) or "sv"
                self.asr_ms, self.asr_ljud_s = int((time.perf_counter() - t) * 1000), round(len(audio) / SR_ASR, 1)
                self.marks.setdefault("first_text", time.time() - self.t0)
            if getattr(self, "_klar", None) and not self.sprak_busy:
                self._klar.set()
            self._maybe_transcribe()
            ny, deltext = getattr(self, "ny_text", None), "" if is_hallucination(self.text) else self.text
        if ny and deltext and not self.closed:  # svar i förväg (server.py): direkt, inte med nästa ljudbit
            ny(deltext)

    def _maybe_transcribe(self):
        if self.ears is not None and self.speech and getattr(self, "sprak", "auto") in ("auto", "sv"):
            return self._maybe_strom()
        if self.busy or not self.speech:
            return
        n, end = len(self.a16), self._speech_end()
        trailing = n - end
        new_speech = end - self.text_upto
        pause_started = trailing >= int(PAUS_START_S * SR_ASR) and self.text_upto < end
        if new_speech >= STEP_S * SR_ASR or pause_started or (self.final and self.text_upto < n):
            self.busy = True
            start = self.las_idx or max(0, self.speech[0]["start"] - int(0.3 * SR_ASR))
            # mitt i talet (inte i en paus, där sluttolkningen ska gå direkt): lås texten fram till senaste pausen
            g = 0 if (pause_started or self.final or self.transcribe_segs is None) else self._las_kandidat(start, n)
            if g:
                threading.Thread(target=self._run_las, args=(self.a16[start:g].copy(), g), daemon=True).start()
                return
            audio, upto = self.a16[start:n].copy(), n
            threading.Thread(target=self._run, args=(audio, upto, start), daemon=True).start()

    def _las_kandidat(self, start: int, n: int) -> int:
        """Senaste pausen (mitten av en VAD-lucka) som ligger minst LAS_MIN_S efter start och LAS_KVAR_S före nu."""
        for a, b in zip(reversed(self.speech[:-1]), reversed(self.speech[1:])):
            mitt = (a["end"] + b["start"]) // 2
            if n - mitt >= LAS_KVAR_S * SR_ASR and mitt - start >= LAS_MIN_S * SR_ASR:
                return mitt
        return 0

    def _run_las(self, audio, g: int):
        """Tolkar ljudet fram till pausen g en sista gång och låser texten; sedan tolkas bara det som kommer efter."""
        try:
            segs, lang = self.transcribe_segs(audio, getattr(self, "lang_lock", None) or getattr(self, "sprak", "auto"),
                                              self.las_text[-200:])
            ny = " ".join(t for _, t in segs).strip()
            if len(audio) >= 2 * SR_ASR:
                self.lang_lock = lang
        except Exception as e:  # noqa: BLE001 - utan låsning tolkas allt om som förut
            print("lyssna: låsningen misslyckades:", e, flush=True)
            ny = None
        with self.lock:
            if ny is not None and not is_hallucination(ny):
                self.las_text = (self.las_text + " " + ny).strip()
                self.las_idx = g
            self.busy = False
            self._maybe_transcribe()

    def _run(self, audio, upto, start=0):
        t_asr = time.perf_counter()
        segs = None
        try:
            # Språket avgörs en gång per yttrande ("auto", standard) och gäller sedan för resten av det: svenska,
            # engelska eller tyska. Kan också låsas med ?sprak=sv|en|de.
            sprak = getattr(self, "lang_lock", None) or getattr(self, "sprak", "auto")
            if self.transcribe_segs is not None:
                segs, lang = self.transcribe_segs(audio, sprak, self.las_text[-200:])
                text = (self.las_text + " " + " ".join(t for _, t in segs)).strip()
            else:
                text, lang = self.transcribe(audio, sprak)
            text = rensa(text)
            # Språket låses först efter 2 s ljud: början av "Vad blir tjugotre delat med fyra?" (0,8 s) bedömdes som
            # engelska och hela frågan blev "It's 23 divided by 4" (mattedemon 2026-12-03). Före det avgörs det på nytt
            # varje pass, och det senaste gäller.
            self.lang = lang
            if len(audio) >= 2 * SR_ASR:
                self.lang_lock = lang
        except Exception as e:  # tolkningen får aldrig fastna
            print("lyssna: tolkning misslyckades:", e, flush=True)
            text = self.text
        with self.lock:
            self.asr_ms = int((time.perf_counter() - t_asr) * 1000)
            self.asr_ljud_s = round(len(audio) / SR_ASR, 1)
            # passen i turen (loggas vid turslutet): när passet slutade (s efter turens början), ms, ljud, språkläge
            self.pass_logg = (getattr(self, "pass_logg", []) + [(round(time.time() - self.t0, 2), self.asr_ms,
                              self.asr_ljud_s, sprak)])[-8:]
            self.text, self.text_upto, self.busy = text, upto, False
            self.marks.setdefault("first_text", time.time() - self.t0)
            if getattr(self, "_klar", None):
                self._klar.set()
            self._maybe_transcribe()

    def _status(self) -> dict:
        n = len(self.a16)
        dur = n / SR_ASR
        partial = "" if is_hallucination(self.text) else self.text
        base = {"partial": partial, "s": round(dur, 2)}
        if not self.speech:
            if dur >= NOISE_S or self.final:
                return {**base, "state": "noise"}
            return {**base, "state": "listening"}
        end = self._speech_end()
        trailing_ms = (n - end) / SR_ASR * 1000
        covered = self.text_upto >= end and (self.ears is not None or not self.busy) and self._sprak_klart()
        if dur >= MAX_S + 5:  # hänger aldrig: kom ljudet hela tiden (tolkningen kom aldrig ikapp) blev det minuter
            return self._done(partial)
        if self.final or dur >= MAX_S:
            if self.text_upto >= n and not self.busy:
                return self._done(partial)
            return {**base, "state": "listening"}
        need = LONG_MS if looks_unfinished(partial) else FRAGA_MS if partial.rstrip().endswith("?") else PAUSE_MS
        # Turslut från ljudet (turslut.py): Smart Turn v3.2 för engelska och tyska, egen svensk modell för svenska,
        # när texten redan ser färdig ut. Hör modellen ett avslut räcker 200 ms tystnad; annars gäller gränserna ovan.
        sprak = getattr(self, "lang", None) or "sv"
        snabb = SNABB and sprak == "sv"
        self._smart_p = -1.0
        if need < LONG_MS and covered and partial.rstrip()[-1:] in ("?", ".", "!") and turslut.finns(sprak):
            kort = SMART_MS if partial.rstrip().endswith("?") else (SMART_PUNKT_SV_MS if sprak == "sv" else SMART_PUNKT_MS)
            if snabb and HALSNING.match(partial):
                need = SNABB_HALSNING
            elif snabb and hel_fraga(partial):
                need = SNABB_FRAGA
            elif kort <= trailing_ms < need:  # bara när svaret kan avgöra: före kort är det för tidigt, efter need är det klart
                try:
                    self._smart_p, self.marks["smart_ms"] = turslut.sannolikhet(self.a16[:n], sprak)
                except Exception as e:  # noqa: BLE001 - utan modellen gäller tystnadsgränserna
                    print("turslut:", e, flush=True)
                if self._smart_p >= (SMART_P_SV if sprak == "sv" else SMART_P):
                    need = kort
        if trailing_ms >= need and covered:
            return {**self._done(partial), "tystnad_ms": int(trailing_ms), "asr_ms": getattr(self, "asr_ms", None),
                    "asr_ljud_s": getattr(self, "asr_ljud_s", None),
                    "smart_p": round(self._smart_p, 2)}
        return {**base, "state": "listening", "tystnad_ms": int(trailing_ms), "behover_ms": need, "tackt": covered,
                "tal_s": round(sum(s["end"] - s["start"] for s in self.speech) / SR_ASR, 2),  # avbrott: hur mycket tal
                "sprak": getattr(self, "lang", None) or "sv"}

    def kandidat(self, partial: str) -> str:
        """Texten som _done skulle ge just nu (för den spekulativa starten i server.py)."""
        sprak = getattr(self, "lang", None) or "sv"
        return refine(partial) if sprak == "sv" else partial.strip()

    def _done(self, partial: str) -> dict:
        self.closed = True
        speech_s = sum(s["end"] - s["start"] for s in self.speech) / SR_ASR
        if not partial or speech_s < 0.25:
            return {"state": "noise", "partial": partial}
        sprak = getattr(self, "lang", None) or "sv"
        return {"state": "done", "text": refine(partial) if sprak == "sv" else partial.strip(), "raw": partial,
                "speech_s": round(speech_s, 2), "sprak": sprak}

    def wav(self) -> bytes:
        """Hela yttrandet i mikrofonens takt (48 kHz), som wav: för röstigenkänning och röstträning."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(np.concatenate(self.raw).tobytes() if self.raw else b"")
        return buf.getvalue()


class Sessions:
    def __init__(self, transcribe, transcribe_segs=None, ears=None):
        self.transcribe, self.transcribe_segs, self.ears = transcribe, transcribe_segs, ears
        self.items: dict[str, Session] = {}
        self.lock = threading.Lock()

    def get(self, sid: str, sr: int) -> Session:
        with self.lock:
            now = time.time()
            for k in [k for k, s in self.items.items() if now - s.seen > IDLE_S or s.closed]:
                if k != sid:
                    del self.items[k]
            if sid not in self.items:
                self.items[sid] = Session(sid, sr, self.transcribe, self.transcribe_segs, self.ears)
            return self.items[sid]

    def drop(self, sid: str):
        with self.lock:
            self.items.pop(sid, None)
