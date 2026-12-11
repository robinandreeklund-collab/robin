"""Tvillingen i webbläsaren: ansikte (twin/index.html) + hjärna (brain/) + röst + tal till text, helt lokalt.

  brain\\.venv\\Scripts\\python.exe twin\\app\\server.py          ->  http://127.0.0.1:8790
  ?vem=elsa i adressen pratar som ett av barnen.

Kräver att twin/private/ har model.json + photo.jpg (+ teeth.png), byggda med twin/build_model.py.

- Tal till text: KB-Whisper large (KBLab, svensk) via faster-whisper på GPU:n.
- Text till tal: Piper (sv_SE-nst, lokal neural röst) tills Robins egen röst finns.
- Svaret strömmas: varje mening blir ljud så fort den är klar, så tvillingen börjar prata direkt.
"""
import http.client
import lokal_anslutning  # varje nytt anrop till tjänsterna på 127.0.0.1 kostade en klocktick (15 ms) i Windows
lokal_anslutning.installera()
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
REPO = TWIN.parent
PRIVATE = TWIN / "private"
sys.path.insert(0, str(REPO / "brain"))

from robin_brain import Twin, forlas
from robin_brain.twin import SEE  # noqa: E402

PORT = int(os.environ.get("TWIN_PORT", "8790"))
VOICE_URL = os.environ.get("TWIN_VOICE_URL", "http://127.0.0.1:8792")  # igenkänning (ansikte, röst)
TTS_URL = os.environ.get("TWIN_TTS_URL", "http://127.0.0.1:8797")  # talet (voice_server_vox.py på 8797 med VoxCPM2)
VOCAB = ("Robin, Evelina, Elton, Ellie, Tula, Fröjd, Hjo, Vättern, Crewlo, Vättaporten, Kupatana, "
         "Sven Fridén, Fredrik Åberg, Marie, Kerstin, Agnes, Bergboms, Blekinge Tekniska Högskola.")  # Robins klonade röst (Chatterbox)
SENTENCE_END = re.compile(r"(.+?[.!?…:])(\s+|$)", re.S)
TOOL_TAG = re.compile(r"<\s*rorelse\b[^>]*?namn\s*=\s*[\"']?(\w+)[^>]*>|<[^>]{0,80}>")


def strip_tags(text: str) -> tuple[str, list[str]]:
    """Tar bort taggar ur texten och ger gesterna i <rorelse namn="..."> tillbaka."""
    gestures = [m.group(1) for m in TOOL_TAG.finditer(text) if m.group(1)]
    return re.sub(r"\s{2,}", " ", TOOL_TAG.sub(" ", text)).strip(), gestures


# ---------------- text till tal (Piper, lokal neural svensk röst) ----------------
class Voice:
    """Piper (rhasspy) med rösten sv_SE-nst (man). Körs på CPU, under 0,1 s per mening.
    Byts mot Robins egen klonade röst när den finns (research §4)."""

    def __init__(self, name: str = os.environ.get("TWIN_VOICE", "nst")):
        self.name, self.voice = name, None  # Piper laddas först när VoxCPM inte svarar (reserv, tar annars RAM)
        self.lock = threading.Lock()

    def _piper(self):
        if self.voice is None:
            from huggingface_hub import hf_hub_download
            from piper import PiperVoice
            base = f"sv/sv_SE/{self.name}/medium/sv_SE-{self.name}-medium.onnx"
            hf_hub_download("rhasspy/piper-voices", base + ".json")
            self.voice = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", base))
        return self.voice

    def say(self, text: str) -> bytes:
        """Robins klonade röst från röstservern (twin/voice/voice_server.py) om den kör, annars Piper."""
        import io
        import urllib.request
        import wave
        try:
            req = urllib.request.Request(TTS_URL + "/say", data=text.encode("utf-8"), method="POST",
                                         headers={"Content-Type": "text/plain; charset=utf-8"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception:
            pass
        buf = io.BytesIO()
        with self.lock:
            v = self._piper()
            with wave.open(buf, "wb") as w:
                v.synthesize_wav(text, w)
        return buf.getvalue()

# ---------------- tal till text (KB-Whisper) ----------------
# TWIN_STROM=1: svenskan tolkas av den strömmande KB-Whisper i röstens process (twin/asr), se lyssna.Session._run_strom
STROM = os.environ.get("TWIN_STROM", "0") == "1"


class Ears:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()
        self._trad, self._strom_koll = threading.local(), (0.0, False)

    @staticmethod
    def _dll():
        # cuBLAS/cuDNN från pip-paketen nvidia-* måste hittas av CTranslate2 på Windows.
        import site
        for sp in site.getsitepackages():
            for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
                p = Path(sp) / sub
                if p.exists():
                    os.add_dll_directory(str(p))
                    os.environ["PATH"] = str(p) + os.pathsep + os.environ["PATH"]

    def _load(self):
        self._dll()
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download
        path = snapshot_download("KBLab/kb-whisper-large", allow_patterns=[
            "model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"])
        self.model = WhisperModel(path, device="cuda", compute_type="int8_float16")  # halva minnet; kortet delas med Qwen
        self.model.hf_tokenizer.model.dropout = None  # KB-Whispers fil har kvar träningens slump: ordlistan delades upp olika varje gång

    def warm(self):
        if STROM and self.strom_finns():  # den strömmande taltolken sköter svenskan: ingen andra KB-Whisper på kortet
            return
        with self.lock:
            if self.model is None:
                self._load()

    def _strom_conn(self):
        import http.client
        c = getattr(self._trad, "c", None)
        if c is None:
            c = self._trad.c = http.client.HTTPConnection("127.0.0.1", 8796, timeout=10)
        return c

    def strom_finns(self) -> bool:
        if time.time() - self._strom_koll[0] > (60 if self._strom_koll[1] else 5):
            try:
                c = self._strom_conn()
                c.request("GET", "/")
                ok = bool(json.loads(c.getresponse().read()).get("redo"))
            except (OSError, ValueError):
                self._trad.c, ok = None, False
            self._strom_koll = (time.time(), ok)
        return self._strom_koll[1]

    def strom(self, samples, sid: str = "") -> str | None:
        """Svenska genom den strömmande taltolken (twin/asr, ca 35 ms per pass). None: den svarar inte."""
        import http.client
        import numpy as np
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        for _ in (0, 1):
            try:
                c = self._strom_conn()
                c.request("POST", "/tolka?sid=" + sid, pcm, {"Content-Type": "application/octet-stream"})
                r = c.getresponse()
                d = json.loads(r.read())
                return _ren_text(d["text"]) if r.status == 200 else None
            except (http.client.HTTPException, OSError, ValueError):
                self._trad.c = None
        self._strom_koll = (time.time(), False)
        return None

    def _flersprakig(self):
        """Whisper large-v3-turbo (redan i HF-cachen) för engelska och "auto": KB-Whisper är tränad bara på svenska och
        översätter allt till svenska, även med language="en" (Meet-demot 2026-12-03). Laddas först när den behövs."""
        if getattr(self, "turbo", None) is None:
            self._dll()
            from faster_whisper import WhisperModel
            from huggingface_hub import snapshot_download
            path = snapshot_download("mobiuslabsgmbh/faster-whisper-large-v3-turbo", local_files_only=True, allow_patterns=[
                "model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"])
            self.turbo = WhisperModel(path, device="cuda", compute_type="int8_float16")
        return self.turbo

    def hear(self, audio: bytes) -> str:
        self.warm()
        # Avkoda med ffmpeg (webm/opus från webbläsaren, wav, m4a ...) till 16 kHz mono float32.
        # faster-whispers egen avkodning kräver en PyAV-version som saknar färdiga hjul för Windows.
        import numpy as np
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le",
                              "-ac", "1", "-ar", "16000", "pipe:1"], input=audio, capture_output=True, check=True).stdout
        samples = np.frombuffer(pcm, dtype=np.float32)
        text, self.senaste_sprak = self.transcribe_sprak(samples, "auto", vad=True)
        return text

    def sprak_for(self, samples) -> str:
        """Vilket språk pratar man? Robin pratar svenska, engelska och lite tyska. Den flerspråkiga modellen avgör (ett
        kodarpass, ~50 ms); osäkert, eller ett grannspråk som Whisper blandar ihop med svenska: svenska."""
        m = self._flersprakig()
        lang, prob, _ = m.detect_language(audio=samples[:16000 * 30])
        kort = len(samples) < 16000 * 1.5  # "Come to see me." (0,8 s svenska) blev engelska: korta yttranden kräver mer
        # "Femtiosex!" (1,4 s) gav en 0,88 rent och över 0,9 genom appens ljudström: svaret kom på engelska. Ett ensamt
        # ord på svenska kan likna vad som helst, så korta yttranden kräver nästan full säkerhet.
        if lang in ("en", "de") and prob >= (0.97 if kort else 0.95 if len(samples) < 16000 * 2.5 else 0.6):
            return lang
        # Under 2,5 s är jämförelsen nedan opålitlig: "Femtiosex!" (1,7 s med förrullning) fick tyska -0,35 mot svenska
        # -0,47, och svaret kom på tyska (mattedemon 2026-12-03). Ett kort yttrande som inte är säkert något annat: svenska.
        if (lang == "sv" and prob >= 0.9) or len(samples) < 16000 * 2.5:
            return "sv"
        # Osäkert: tyska med svensk brytning (VoxCPM-klonen, och troligen Robin själv) gav "sv 0,72, de 0,03". Den tolkning
        # modellen tror mest på (vägt medel av avg_logprob) avgör: tyska -0,37 mot svenska -0,47 på det provet.
        basta, bast = "sv", -9.0
        for l in ("sv", "en", "de"):
            segs = list(m.transcribe(samples, language=l, beam_size=1, condition_on_previous_text=False)[0])
            tid = sum(s.end - s.start for s in segs)
            lp = sum(s.avg_logprob * (s.end - s.start) for s in segs) / tid if tid else -9.0
            if lp > bast:
                basta, bast = l, lp
        return basta

    def sprak_for_last(self, samples) -> str:
        with self.lock:
            return self.sprak_for(samples)

    def transcribe_sprak(self, samples, sprak: str = "auto", vad: bool = False) -> tuple[str, str]:
        """(text, språk). sprak: "sv", "en", "de" eller "auto" (avgörs per yttrande). Svenska går genom KB-Whisper
        (bäst på svenska, men den översätter allt annat till svenska, även med language="en"); engelska och tyska genom
        large-v3-turbo."""
        self.warm()
        with self.lock:
            if sprak == "auto":
                sprak = self.sprak_for(samples)
            if sprak in ("en", "de"):
                segs, _ = self._flersprakig().transcribe(samples, language=sprak, beam_size=5, vad_filter=vad,
                                                         condition_on_previous_text=False, **ETT_FORSOK)
            else:
                sprak = "sv"
                if STROM and (t_ := self.strom(samples)) is not None:
                    return t_, sprak
                if self.model is None:
                    self._load()
                # Namn och ord som Whisper annars hör fel ("Crewlo" blev "Cruel").
                segs, _ = self.model.transcribe(samples, language="sv", beam_size=5, vad_filter=vad,
                                                initial_prompt=VOCAB, condition_on_previous_text=False, **ETT_FORSOK)
            return " ".join(t for s in segs if (t := _ren_text(s.text))).strip(), sprak

    def transcribe_segs(self, samples, sprak: str = "auto", fore: str = "") -> tuple[list, str]:
        """([(slut i sekunder, text)], språk) för lyssnaren (lyssna.py): med segmentens sluttider kan den låsa texten
        fram till en paus och bara tolka om det som sagts efter den. fore: den låsta texten (ger sammanhang)."""
        self.warm()
        t0 = time.perf_counter()
        with self.lock:
            t1 = time.perf_counter()
            auto = sprak == "auto"
            if auto:
                sprak = self.sprak_for(samples)
            t2 = time.perf_counter()
            if sprak in ("en", "de"):
                segs, _ = self._flersprakig().transcribe(samples, language=sprak, beam_size=5,
                                                         initial_prompt=fore or None, condition_on_previous_text=False, **ETT_FORSOK)
            else:
                sprak = "sv"
                if self.model is None:
                    self._load()
                segs, _ = self.model.transcribe(samples, language="sv", beam_size=5,
                                                initial_prompt=(VOCAB + " " + fore).strip(),
                                                condition_on_previous_text=False, **ETT_FORSOK)
            ut = [(s.end, t) for s in segs if (t := _ren_text(s.text))]
            # Var tiden i en tolkning går (loggas vid turslutet): väntan på låset (ett annat pass räknar), språkvalet
            # (bara när språket inte är låst) och själva tolkningen.
            self.tider = {"vant_ms": round((t1 - t0) * 1000), "sprak_ms": round((t2 - t1) * 1000) if auto else None,
                          "tolk_ms": round((time.perf_counter() - t2) * 1000), "ljud_s": round(len(samples) / 16000, 1)}
            return ut, sprak

    def transcribe(self, samples, sprak: str = "sv") -> str:
        """Bara texten (uppvärmningen och äldre anrop)."""
        return self.transcribe_sprak(samples, sprak)[0]


VOICE, EARS = Voice(), Ears()
# Whisper tolkar om med högre temperatur när första försöket ser osäkert ut (temperaturtrappan). På 60 riktiga
# svenska turer kostade det 45 ms i median och 130 ms i p95 utan bättre text (5 turer skilde: brus och småord), och
# engelska mötesfrågor tolkades aldrig om (2026-12-07). Ett försök; en ensam tidsmarkör ("<|38.38|>") är ingen text.
ETT_FORSOK = {"temperature": 0.0}


def _ren_text(t: str) -> str:
    return re.sub(r"<\|[^|]*\|>", " ", t or "").strip()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lyssna  # noqa: E402
import talord  # noqa: E402
LISTEN = lyssna.Sessions(EARS.transcribe_sprak, EARS.transcribe_segs, EARS if STROM else None)
FACE_URL = os.environ.get("TWIN_FACE_URL", "http://127.0.0.1:8794")  # Avatar Forcing (af_server.py)


def face_info() -> dict | None:
    """Ansiktsservern (twin/demo/face_server.py): MuseTalk-video av Robin. None om den inte kör."""
    import urllib.request
    try:
        with urllib.request.urlopen(FACE_URL + "/info", timeout=1) as r:
            return json.loads(r.read())
    except Exception:
        return None


_HANDER = {"t": 0.0, "v": None}


def ssp_hander() -> list[str] | None:
    """Vilka händer (sten, sax, pase) rörelsebanken har, så att tvillingen bara väljer en hand den kan visa.
    Frågas ansiktsservern högst en gång per minut; None om den inte svarar (då gäller alla tre)."""
    if time.time() - _HANDER["t"] < 60:
        return _HANDER["v"]
    try:
        with urllib.request.urlopen(FACE_URL + "/info", timeout=2) as r:
            g = json.loads(r.read())["gestures"]
        _HANDER["v"] = [h for h in ("sten", "sax", "pase") if h in g] or None
    except Exception:
        _HANDER["v"] = None
    _HANDER["t"] = time.time()
    return _HANDER["v"]


# Gester av sig själv (Avatar Forcing och Ditto har samma små gester): en liten nick när han håller med, ett litet
# leende när något är kul, höjda ögonbryn vid en fråga, och då och då en nick i längre svar. Skillens humör styr lite.
AUTO_JA = re.compile(r"^\W*(ja|jo|japp|precis|exakt|absolut|visst|självklart|klart|okej|mm)\b", re.I)
# Rösten läser alltid med det lugna grundklippet (humörklippen glad/busig/bestämd/berättande lät som en annan röst).
# TWIN_ROST_HUMOR=1: humörklipp igen, men låst per svar.
LAS_ROST_NEUTRAL = os.environ.get("TWIN_ROST_HUMOR") != "1"
# Inställsamma inledningar läses inte upp (Meet-granskningen 2026-12-07: "You're absolutely right" trots personan)
# Meet-demon (granskning 2026-12-07): säkerhetsrådet hör bara hemma i svaret på frågan om hur man vet att det är Robin.
MOTE_SAKERHET = re.compile(r"\b(verif\w*|call ?back|ring back|code ?word|approv\w*|deepfake\w*|scam\w*|fraud|secur\w*)\b", re.I)
MOTE_SERIOST = re.compile(r"^\s*(but |and )?(seriously|honestly though|on a serious note)\b", re.I)
MOTE_SAKERHET_FRAGA = re.compile(r"\b(how (do|can|would) (i|we|you) know|really (him|you|robin)|real robin calls|risk\w*|"
                                 r"verif\w*|scam\w*|fraud|deepfake\w*|safe\w*)\b", re.I)
# svenska ord och fel genus i tyska svar ("Grafikkort", "Robins digitale Zwilling")
MOTE_TYSKA = [(re.compile(r"\bGrafikkort\w*", re.I), "Grafikkarte"), (re.compile(r"\bdigitale Zwilling\b"), "digitaler Zwilling"),
              (re.compile(r"\b(auf|an|in|mit|von) (seinem|meinem|einem|dem) Grafikkarte\b"), lambda m: f"{m[1]} {m[2][:-1]}r Grafikkarte"),
              (re.compile(r"\bIch fahre auf\b"), "Ich laufe auf")]
MOTE_INSMICKER = re.compile(r"\b(you'?re|you are) (absolutely |totally |so |completely )?right\b", re.I)
# motfrågan delas ibland vid kolon ("What do you think matters more in a meeting: speed or ...?"): känns igen på början
MOTE_FRAGESTART = re.compile(r"^\s*(what|how|which|why|do you|did you|are you|would you|have you|was|wie|welche\w*|haben sie|möchten sie)\b", re.I)
# "You're right that X, but Y" mitt i svaret (tagning 10: tre av nio svar) blir "X, but Y". Inte "about": "You're
# right about the timing, but" blev "The timing, but".
INSMICKER = re.compile(r"^\s*(you'?re|you are) (absolutely |totally |so |completely )?right(\s+that\b|( about (one|that|this) thing)?( though)?\s*[,;:.!—–-]+)\s*|^\s*(great|good|excellent) question\s*[,;:.!—–-]+\s*|^\s*(du har (helt )?rätt|bra fråga)\s*[,;:.!—–-]+\s*", re.I)
AUTO_GLAD = re.compile(r"\b(haha|hehe|kul|roligt|härligt|grattis|toppen|underbart|mysigt|älskar|grymt|bra jobbat|"
                       r"awesome|amazing|love|fun|funny|great|cool|nice try|toll|super|lustig)\b", re.I)
AUTO_GEST_PAUS = 2.0  # s mellan två egna gester
# Rösten väntade förut på att hjärnan skrev klart (högst 3 s), för att röst, ansikte och språkmodell krockade på
# grafikkortet. Med 9B-modellen är hjärnan klar efter 0,3-0,9 s, och A/B-testet 2026-12-05 (7+7 svar, samma frågor):
# parallellt kom första ljudet 0,14 s tidigare (median 0,32 mot 0,46 s efter första ordet), utan ett enda glapp på 28 svar.
RT_HALL_S = float(os.environ.get("TWIN_RT_HALL_S", "0"))  # så länge rösten väntar på att hjärnan skriver klart
RT_LOGG = REPO / "brain" / "data" / "rt_logg.jsonl"  # tidslinje per svar och bakgrundsjobb (analys_lagg.py)
RT_LOGG_LAS = threading.Lock()


def rt_logg(obj: dict):
    try:
        with RT_LOGG_LAS, open(RT_LOGG, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except OSError:
        pass


# Uppvärmning: hela kedjan (hörsel, hjärna, röst, ansikte) körs en gång innan man kan börja prata, så att första
# riktiga svaret inte laggar. Sidan (app.html) låser "Starta samtal" tills redo. Efter en paus på VARM_PAUS s utan
# svar värms den igen när sidan öppnas (grafikminnet kan ha flyttats ut av Windows under tiden).
VARM = {"redo": False, "steg": "startar", "senast": 0.0, "pagar": False}
VARM_LAS = threading.Lock()
VARM_PAUS = float(os.environ.get("TWIN_VARM_PAUS", "300"))


def varm_upp():
    with VARM_LAS:
        if VARM["pagar"]:
            return
        VARM.update(pagar=True, redo=False)

    def kor():
        import numpy as np
        t = time.perf_counter()
        try:
            VARM["steg"] = "hörseln"
            EARS.transcribe(np.zeros(16000, dtype=np.float32))
            EARS.transcribe_sprak(np.zeros(16000, dtype=np.float32), "auto")
            for namn, url in (("hjärnan", "http://127.0.0.1:1234/v1/models"), ("rösten", TTS_URL + "/"),
                              ("ansiktet", FACE_URL + "/info")):
                VARM["steg"] = f"väntar på {namn}"
                for _ in range(300):  # högst 10 min: servrarna kan fortfarande starta
                    try:
                        urllib.request.urlopen(url, timeout=2).read()
                        break
                    except Exception:  # noqa: BLE001
                        time.sleep(2)
            for i, fraga in enumerate(("Hej! Hur mår du idag?", "Vad ska du göra i helgen?")):
                VARM["steg"] = f"hela kedjan ({i + 1}/2)"
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/rt", method="POST",
                                             data=json.dumps({"text": fraga, "vem": "robin", "test": True}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    r.read()
            # Röstens humörklipp och bildläsningen på engelska: första bildfrågan efter en omstart fick annars 1,5-3,3 s
            # per fras i rösten och en lång tankepaus (mat_hack.py 2026-12-06).
            VARM["steg"] = "röstens humör"
            for humor in ["neutral"] + sorted(f.stem for f in (REPO / "twin" / "voice" / "ljud" / "humor").glob("*.wav")):
                try:
                    with urllib.request.urlopen(urllib.request.Request(f"{TTS_URL}/say_stream?humor={humor}", method="POST",
                                                data="Okay, let me see here.".encode()), timeout=60) as r:
                        r.read()
                except Exception as e:  # noqa: BLE001
                    print("uppvärmning (röst):", humor, e, flush=True)
            try:
                import base64 as _b64
                import io as _io
                from PIL import Image, ImageDraw
                bild = Image.new("RGB", (1024, 576), "white")
                ImageDraw.Draw(bild).text((40, 40), "def reply(text):\n    time.sleep(0.5)\n    return text", fill="black")
                ut = _io.BytesIO()
                bild.save(ut, "JPEG", quality=80)
                VARM["steg"] = "bilden"
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/rt", method="POST", headers={"Content-Type": "application/json"},
                                             data=json.dumps({"text": "Can you see what I'm showing you right now?", "vem": "publik",
                                                              "kanal": "meet", "sprak": "en", "test": True,
                                                              "bild": _b64.b64encode(ut.getvalue()).decode()}).encode())
                with urllib.request.urlopen(req, timeout=180) as r:
                    r.read()
            except Exception as e:  # noqa: BLE001
                print("uppvärmning (bilden):", e, flush=True)
            try:  # publiktvillingen (Meet) och integritetsvaktens exempelbank: första mötesfrågan tog annars 2,2 s
                VARM["steg"] = "publiken"
                from robin_brain import vakt as integritet
                integritet._bank(twin_for("publik", False, "meet")[0].memory)
            except Exception as e:  # noqa: BLE001
                print("uppvärmning (publiken):", e, flush=True)
            print(f"uppvärmd på {time.perf_counter() - t:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001  uppvärmningen får aldrig låsa appen
            print("uppvärmning:", e, flush=True)
        VARM.update(redo=True, steg="redo", pagar=False, senast=time.time())
    threading.Thread(target=kor, daemon=True, name="varm").start()


RT_AKTIVA = [0]  # svar som räknas just nu (röst/ansikte/hjärna på grafikkortet)
RT_AKTIVA_LAS = threading.Lock()
# Pågående svar per kanal (mötet): /api/avbruten stoppar dem direkt. Förut märkte servern avbrottet först när nästa
# paket skulle skrivas, och ansiktstråden väntade upp till FORE_MAX_S på uppspelningen. Under tiden höll det
# avbrutna svaret ansiktets ström, och mötet såg en stillbild i 1,7-2,4 s (repetition 10, 2026-12-06).
RT_PAGAR: dict = {}
# De senaste svaren, per svarsnummer från webbappen ("svar") eller kanal: vad /api/avbruten behöver för att stoppa just
# det svaret och klippa just dess rad i historiken. Ligger kvar efter att svaret räknats klart (uppspelningen pågår då än).
RT_SVAR: dict = {}


def klipp_svar(post: dict, sagt: str) -> str:
    """Historiken får bara det som hann höras. Kallas med tvillingens lås. Svarets rader är de första efter rad_fore:
    förut klipptes den senaste raden, och avbröts svaret innan det sparats blev det förra svaret klippt i stället."""
    tw = post["twin"]
    ny = (sagt + " ... [blev avbruten här]").strip() if sagt else "[blev avbruten innan något hann sägas]"
    rader = tw.con.execute("SELECT id, roll, text, tid, meddelanden FROM samtal WHERE person = ? AND id > ? ORDER BY id LIMIT 3",
                           (tw.listener, post["rad_fore"])).fetchall()
    if not rader or rader[0]["roll"] != "user":
        return "inget sparat"
    if len(rader) == 1:  # hjärnan stoppades innan svaret sparades
        tw.con.execute("INSERT INTO samtal (person, roll, text, tid) VALUES (?, 'assistant', ?, ?)",
                       (tw.listener, ny, rader[0]["tid"]))
    elif rader[1]["roll"] == "assistant":
        medd = json.loads(rader[1]["meddelanden"]) if rader[1]["meddelanden"] else None
        if medd:  # verktygsanrop: hjärnan läser de här raderna, inte texten
            medd[-1]["content"] = ny
        tw.con.execute("UPDATE samtal SET text = ?, meddelanden = ? WHERE id = ?",
                       (ny, json.dumps(medd, ensure_ascii=False) if medd else None, rader[1]["id"]))
    else:  # nästa fråga hann sparas
        return "nästa fråga hann före"
    tw.con.commit()
    if len(rader) < 3:
        tw._senast = {**getattr(tw, "_senast", {}), "assistant": ny}
    return f"svaret klippt till {len(sagt)} tecken"


def hittills_senare(twin, lock, vanta_s: float = 0.5):
    """Samtalet hittills (brain/robin_brain/samtal_hittills.py) skrivs om när svaret är färdigräknat: röst och ansikte
    är då klara (webbläsaren spelar bara upp), så hjärnan krockar inte med dem. Räknas ett annat svar väntar den;
    hinner den inte används förra sammanfattningen."""
    if twin.listener == "publik":  # används aldrig offentligt (twin._context), och krockade med nästa fråga (mat_hack.py)
        return

    def kor():
        time.sleep(vanta_s)
        for _ in range(4):
            with RT_AKTIVA_LAS:
                ledigt = RT_AKTIVA[0] == 0
            if ledigt and lock.acquire(blocking=False):
                try:
                    t, w0 = time.perf_counter(), time.time()
                    if twin.uppdatera_hittills():
                        print(f"samtalet hittills ({twin.listener}): {time.perf_counter() - t:.2f} s", flush=True)
                        rt_logg({"typ": "bakgrund", "jobb": "samtal_hittills", "start": w0, "slut": time.time()})
                except Exception as e:  # noqa: BLE001
                    print("samtalet hittills:", e, flush=True)
                finally:
                    lock.release()
                return
            time.sleep(4)
    threading.Thread(target=kor, daemon=True, name="hittills").start()


OBS_INTERVALL_S = 600  # högst en observation var tionde minut


def observera_senare(twin, lock, kanal):
    """Kamerans observation om Robin (brain/robin_brain/nu.py): efter ett svar till Robin i appen, när kameran nyss
    kände igen honom och grafikkortet är ledigt. Robins beslut 2026-12-06: bara om Robin, privat, inga bilder sparas,
    inget om barnen (nämns någon annan kastas anteckningen), raderas efter 7 dagar."""
    from robin_brain import config as _cfg
    if kanal or not twin.is_owner or not _cfg.HJARNAN_SER:  # hjärnan utan syn
        return
    cam = dict(kamera(None))
    if (not cam.get("jpg") or time.time() - cam.get("t", 0) > 15 or (PRESENCE.get("name") or "").lower() != "robin"
            or time.time() - PRESENCE.get("t", 0) > 30):
        return
    from robin_brain import nu
    from datetime import datetime as _dt
    sist = nu.senast_observerad(twin.con)
    if sist and (_dt.now() - sist).total_seconds() < OBS_INTERVALL_S:
        return

    def kor():
        import base64
        time.sleep(2.0)
        for _ in range(4):
            with RT_AKTIVA_LAS:
                ledigt = RT_AKTIVA[0] == 0
            if ledigt and lock.acquire(blocking=False):
                try:
                    r = twin.client.chat.completions.create(
                        model=CHAT_MODELL(), temperature=0.2, max_tokens=60, extra_body={"reasoning_effort": "none"},
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": "Beskriv på svenska i högst 15 ord hur mannen framför kameran ser ut "
                             "och vad han gör just nu (kläder, min, var han sitter). Nämn inga andra personer. Bara "
                             "beskrivningen."},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cam["jpg"]).decode()}}]}])
                    text = (r.choices[0].message.content or "").strip()
                    if nu.spara_observation(twin.con, text):
                        print(f"kameran (privat, om Robin): {text[:80]}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print("kamerans observation:", e, flush=True)
                finally:
                    lock.release()
                return
            time.sleep(4)
    threading.Thread(target=kor, daemon=True, name="observera").start()


def CHAT_MODELL() -> str:
    from robin_brain import config as _c
    return _c.CHAT_MODEL


AUTO_FUNDERA = re.compile(r"(?<![a-zåäö])(hmm|jag tror|kanske|bra fråga|låt mig tänka|vet inte riktigt|om jag minns|"
                          r"undrar|beror på)", re.I)


def auto_gest(text: str, humor: str, n: int) -> str | None:
    """En liten gest som passar frasen, eller ingen. Med slump: en människa reagerar inte likadant varje gång, och
    ibland inte alls (det kändes robotaktigt när varje fråga gav höjda ögonbryn)."""
    import random
    t = text.strip()
    if AUTO_GLAD.search(t):
        return "le_liten" if random.random() < 0.85 else None
    if AUTO_JA.match(t):
        return "nick_liten" if random.random() < 0.8 else None
    if AUTO_FUNDERA.search(t):
        return "fundera_liten" if random.random() < 0.7 else None
    if t.endswith("?"):
        return random.choice(["hoja_liten", "luta_liten", None])
    if humor in ("glad", "busig") and random.random() < 0.45:
        return "le_liten"
    if humor == "lugn" and random.random() < 0.3:
        return "luta_liten"
    if n > 0 and random.random() < 0.3:
        return random.choice(["nick_liten", "nick_liten", "luta_liten"])
    return None


def _face_post(state, add=None, wav=b""):
    import urllib.parse
    import urllib.request
    q = {"state": json.dumps(state)}
    if add:
        q["add"] = add
    req = urllib.request.Request(f"{FACE_URL}/render?{urllib.parse.urlencode(q)}", data=wav or b"",
                                 headers={"Content-Type": "audio/wav"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read(), json.loads(r.headers["X-State"]), r.headers.get("X-Resume")


def speak_media(text: str, state: dict | None, add: str | None = None) -> tuple[dict, dict | None]:
    """Text -> röst, och om ansiktsservern kör (state är satt): ett videoklipp av Robin som säger det, med
    gesten `add` inlagd så snart det går. Returnerar händelsen till webbläsaren och tidslinjens nya läge."""
    return face_media(text, VOICE.say(text), state, add)


def face_media(text: str, wav: bytes, state: dict | None, add: str | None = None) -> tuple[dict, dict | None]:
    """Färdig röst -> videoklipp (om ansiktsservern kör), annars bara ljudet."""
    key = uuid.uuid4().hex
    if state is not None:
        try:
            _, mp4, state, resume = _face_post(state, add, wav)
            MEDIA[key] = (mp4, "video/mp4")
            return {"type": "video", "url": f"/media/{key}", "text": text, "resume": int(resume)}, state
        except Exception as e:
            print("ansiktsservern svarade inte:", e, flush=True)
    MEDIA[key] = (wav, "audio/wav")
    return {"type": "audio", "url": f"/media/{key}", "text": text}, state


def finish_gestures(state: dict | None, add: str | None = None) -> dict | None:
    """Stumt klipp som gör klart en gest som inte hann bli färdig medan tvillingen pratade."""
    if state is None or not (add or state.get("g") or state.get("p")):
        return None
    try:
        status, mp4, _, resume = _face_post(state, add)
        if status == 204:
            return None
        key = uuid.uuid4().hex
        MEDIA[key] = (mp4, "video/mp4")
        return {"type": "video", "url": f"/media/{key}", "text": "", "resume": int(resume)}
    except Exception as e:
        print("ansiktsservern svarade inte:", e, flush=True)
        return None

# ---------------- vem pratar? (igenkänningen ligger i röstservern, twin/voice/voice_server.py) ----------------
PRESENCE = {"name": None, "t": 0.0, "kategori": None, "kategori_t": 0.0}  # vem kameran ser; begärt röstläge
SAMTAL = TWIN / "voice" / "samtal"  # Robins egna yttranden, för att träna rösten senare (gitignorerat)


def identity_call(path: str, data: bytes) -> dict | None:
    import urllib.request
    try:
        req = urllib.request.Request(VOICE_URL + path, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except Exception as e:
        print("igenkänning:", e, flush=True)
        return None


VEM_FORE: dict[str, dict] = {}  # lyssningssession -> röstens igenkänning, räknad medan personen pratar (TWIN_FORE)


def vem_fore(sid: str, sess):
    """Räknar rösten i förväg, en gång per ny halvsekund ljud och aldrig två samtidigt för samma session."""
    n = sum(len(r) for r in list(sess.raw)) / max(1, sess.sr)
    f = VEM_FORE.get(sid)
    if n < 1.0 or (f and (f["kor"] or n < f["s"] + 0.5)):
        return
    for k in [k for k, v in list(VEM_FORE.items()) if time.time() - v["t"] > 60]:
        VEM_FORE.pop(k, None)
    ny = VEM_FORE[sid] = {"kor": True, "s": n, "t": time.time(), "v": f["v"] if f else None, "v_s": f["v_s"] if f else 0}

    def kor(wav=sess.wav()):
        try:
            v = identity_call("/identify_voice", wav)
            if v:
                ny["v"], ny["v_s"] = v, n
        finally:
            ny["kor"] = False
    threading.Thread(target=kor, daemon=True, name="vem").start()


def vem_klar(sid: str, sess, text: str) -> dict:
    """Vem som pratade. Finns rösten räknad på minst 60 % av ljudet används den direkt, och yttrandet sparas bredvid (med en
    egen igenkänning på hela ljudet, som förut). Annars räknas allt nu."""
    f = VEM_FORE.pop(sid, None)
    n = sum(len(r) for r in list(sess.raw)) / max(1, sess.sr)
    if not FORE or not f or not f["v"] or f["v_s"] < 0.6 * n:
        return identify_speaker(sess.wav(), text)
    threading.Thread(target=identify_speaker, args=(sess.wav(), text), daemon=True, name="spara-rost").start()
    return vem_av(f["v"])


def vem_av(v: dict) -> dict:
    seen = PRESENCE["name"] if time.time() - PRESENCE["t"] < 8 else None
    is_robin = (bool(v.get("is_robin")) and seen in (None, "robin")) or seen == "robin"
    return {"who": "robin" if is_robin else seen, "voice_score": v.get("robin"), "seen": seen}


def identify_speaker(audio: bytes, text: str) -> dict:
    """Röst + ansikte -> är det Robin? Är det Robin sparas yttrandet (48 kHz wav + text) för röstträning,
    och rösten läggs till som prov så att igenkänningen lär sig laptopens mikrofon. Andra sparas aldrig."""
    try:
        wav48 = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "48000",
                                "-f", "wav", "pipe:1"], input=audio, capture_output=True, check=True).stdout
    except Exception:
        return {"who": None}
    v = identity_call("/identify_voice", wav48) or {}
    seen = PRESENCE["name"] if time.time() - PRESENCE["t"] < 8 else None  # vem kameran ser just nu
    face_recent = seen == "robin"
    # Rösten avgör om det är Robin, men bara när kameran inte tydligt ser någon annan: en barnröst kunde ge en falsk
    # träff, och då pratade tvillingen med Elton som med Robin (och yttrandet sparades för röstträning). Barnens och
    # andras röster sparas aldrig.
    is_robin = (bool(v.get("is_robin")) and seen in (None, "robin")) or face_recent
    if is_robin and text and len(text) > 3:
        day = SAMTAL / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = day / time.strftime("%H%M%S")
        stem.with_suffix(".wav").write_bytes(wav48)
        stem.with_suffix(".txt").write_text(text, encoding="utf-8")
        # Röstläget tvillingen bad om (glad, tröstande, läsa upp ...) gäller i 90 s, annars vanligt samtal.
        kat = PRESENCE["kategori"] if time.time() - PRESENCE["kategori_t"] < 90 else "samtal"
        stem.with_suffix(".json").write_text(json.dumps({"kategori": kat, "text": text, "tid": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                         "rost": v.get("robin"), "ansikte": face_recent},
                                                        ensure_ascii=False), encoding="utf-8")
        if face_recent:  # ansiktet bekräftar: lär rösten att känna igen Robin genom den här mikrofonen
            identity_call("/enroll_voice", wav48)
    return {"who": "robin" if is_robin else seen, "voice_score": v.get("robin"), "seen": seen}


MEDIA: dict[str, tuple[bytes, str]] = {}  # ljud/video per mening, hämtas en gång
TWINS: dict[str, tuple[Twin, threading.Lock]] = {}
TWINS_LOCK = threading.Lock()


# ---------------- hemnätet ----------------
# Appen kan vara nåbar i hemnätet (TWIN_HOST=0.0.0.0, mobilen och laptopen). Förut fick alla på wifi:t ägarens rätt:
# en klient som inte sa vem den var blev Robin, och minnena, träningsrummet och fotot låg öppna (repoanalysen).
# Nu: från datorn själv (127.0.0.1) som förut; en annan enhet måste paras en gång (/para?kod=, koden syns bara på
# datorn, /parkod) och får annars bara det offentliga läget utan verktyg, och 403 på de privata vägarna.
import secrets  # noqa: E402
NYCKEL_FIL = REPO / "brain" / "data" / "app_nyckel.txt"
PARKOD = f"{secrets.randbelow(10 ** 6):06d}"  # ny vid varje start
PRIVATA_VAGAR = ("/api/traning", "/api/minne", "/photo.jpg", "/model.json", "/teeth.png", "/api/intervju",
                 "/api/inspelning", "/api/face", "/api/kamera", "/api/ny_session", "/api/stt", "/api/avbruten")


def app_nyckel() -> str:
    if not NYCKEL_FIL.exists():
        NYCKEL_FIL.parent.mkdir(parents=True, exist_ok=True)
        NYCKEL_FIL.write_text(secrets.token_urlsafe(32), encoding="utf-8")
    return NYCKEL_FIL.read_text(encoding="utf-8").strip()


KANALER = {  # begränsade kanaler (twin/meet/motesrobot.mjs): en rad i systemprompten och inga verktyg
    "meet": "Ni pratar i ett videomöte (Google Meet): hen ser ditt ansikte och hör din röst. Prata som i ett vanligt "
            "videosamtal, kort och vardagligt. Du kan inte göra något åt hen (hemmet, listor, påminnelser).",
    "okand": "Du pratar med någon via en enhet i hemnätet som inte är parad med dig. Var vänlig och kort, och du kan "
             "inte göra något åt hen (hemmet, listor, påminnelser).",
}


# Torrprov (TWIN_TORRPROV=1): testtvillingen (test=1) kör aldrig verktyg eller kodens genvägar och kan inte skriva i
# databasen, så att Robins inspelade repliker ("släck kontoret", "ta bort minnet") kan spelas genom hela kedjan.
TORRPROV = os.environ.get("TWIN_TORRPROV", "0") == "1"


def torrlagg(t: Twin):
    from robin_brain import memory as _m, stamning as _s
    _m._track_async = _s.uppdatera = lambda *a, **k: None
    t.tools.run = lambda *a, **k: json.dumps({"svar": "ok"})
    for namn in ("_ovning", "_bekrafta", "_andra_pek", "_hem", "_ssp", "_krock_fraga"):
        setattr(t, namn, lambda *a, **k: "")
    t.con.execute("PRAGMA query_only=ON")


def twin_for(who: str, test: bool = False, kanal: str | None = None) -> tuple[Twin, threading.Lock]:
    """test=True (twin/app/test_rt.py): samma person och historik, men repliken sparas inte i samtalshistoriken.
    kanal: en egen tvilling för kanalen (KANALER), utan verktyg och utan kodens genvägar."""
    who = (who or "robin").lower()
    kanal = kanal if kanal in KANALER else None
    key = who + (":test" if test else "") + (f":{kanal}" if kanal else "")
    with TWINS_LOCK:
        if key not in TWINS:
            t = Twin(who, save=not test, interview=not kanal)
            if kanal:
                t.kanal, t.verktyg = KANALER[kanal], set()
            if test and TORRPROV:
                torrlagg(t)
            TWINS[key] = (t, threading.Lock())
        return TWINS[key]


FJARR_W = os.environ.get("TWIN_FJARR_W", "1024")  # bildbredd till andra datorer i nätet (laptopen)


def jpeg_for(screen, ip: str | None = None) -> dict:
    """Bildstorlek i strömmen efter webbläsarens skärm. Mobilen (smal skärm) får 600 px och lite lägre kvalitet:
    med datorstorleken (832 px, kvalitet 90, ca 350 kB per bild) hoppade den över hälften av bildrutorna och
    ljudet hackade (diag 2026-11-30: 100-280 MB per svar). Andra datorer i nätet får FJARR_W px: laptopen hoppade
    över 2-3 % av 1280-bilderna (avkodningen hann inte, analys_lagg.py 2026-12-03). Samma val för tal och lyssnande,
    annars byter bilden storlek mitt i strömmen."""
    try:
        w, h = float(screen["w"]), float(screen["h"])
        if w == h == 720:  # mötesroboten: ansiktet visas i 720 px i mötets kamera, och motorn ritar den storleken direkt
            return {"w": "720", "q": "85"}
        if min(w, h) < 700:
            return {"w": "600", "q": "82"}
    except (TypeError, KeyError, ValueError):
        pass
    if ip and not ip.startswith("127.") and ip != "::1" and FJARR_W:
        return {"w": FJARR_W, "q": "86"}
    return {}


PREFETCHED: dict = {}  # lyssningssession -> senast förhämtade delresultat (minnets inbäddning)
TURSLUT: dict = {}  # yttrandets text -> tystnaden när turen räknades som slut (människoprovet, rt-loggen)

# ---------------- omedelbar reaktion ----------------
# Människor byter tur efter ~200 ms och fyller ut med "Hmm." eller "Ja," medan de formulerar sig. Tvillingen spelar
# en förinspelad reaktion i Robins röst (twin/voice/rendera_kvitton.py) direkt när turen är slut, med en gest som
# passar (blicken upp när han tänker, en nick, förvåning), och hjärnan fortsätter därifrån utan att upprepa den.
# Ljudet fyller också ansiktets första block, så att bilden kommer igång direkt (research/som-en-riktig-manniska).
KVITTO_DIR = REPO / "twin" / "voice" / "ljud" / "kvitton"
KVITTO_GEST = {"fraga": "fundera_liten", "pastaende": "nick_liten", "visar": "forvanad"}
KVITTO_VISAR = re.compile(r"\b(see|look|camera|whiteboard|sketch|drawing|code|pull request|who('?s| is) this|holding|"
                          r"ser du|titta|kolla|kameran|teckning|siehst|schau)\b", re.I)
KVITTO_FRAGA = re.compile(r"\?|^\s*(what|why|how|who|which|when|where|can|could|do|does|is|are|would|tell me|give me|"
                          r"vad|varför|hur|vem|vilken|när|var|kan|vill|berätta|was|warum|wie|wer|kannst|erzähl)\b", re.I)
KVITTO_ORD = re.compile(r"^\s*((hmm+|hm+|mm+|mhm|right|okay|ok|yeah|yes|ah|oh|ooh|so|well|ja+|okej|oj|also|alltså|"
                        r"nja|tja)\b[\s,.!…]*)+", re.I)
KVITTON: dict = {}
FYLL_S = 4  # tiondels sekunder tystnad per fyllnad (ett ansiktsblock om 10 bilder)
FYLL_MARGINAL_S = 0.3
FORE_MAX_S = 0.9  # ansiktet ritar högst så långt före uppspelningen (resten av grafikkortet till hjärna och röst)  # fyll när det som skickats räcker kortare än så (ansiktet tar ~0,4 s per block)
KVITTO_BLOCK, KVITTO_LA = int(0.4 * 24000), int(0.28 * 24000)  # ansiktets block och framförhållning (af_motor)


def ladda_kvitton():
    import wave
    import numpy as np
    f = KVITTO_DIR / "kvitton.json"
    if not f.exists():
        return
    import difflib
    for k in json.loads(f.read_text(encoding="utf-8")):
        norm = lambda t: re.sub(r"[^\wåäöß ]", "", t.lower()).split()
        if difflib.SequenceMatcher(None, norm(k["text"]), norm(k.get("hort", ""))).ratio() < 0.5:
            continue  # Whisper hörde något annat ("Mo", "Y'all"): används inte
        with wave.open(str(KVITTO_DIR / k["fil"])) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            sr = w.getframerate()
        if sr != 24000:
            continue
        tal = np.flatnonzero(np.abs(pcm) > 700)  # tystnad i början och slutet bort (60 ms kvar)
        if len(tal):
            pcm = pcm[max(0, tal[0] - 1440):min(len(pcm), tal[-1] + 1440)]
        # Ansiktet ritar sitt första talblock först när det har 0,8 s ljud (af_motor.vanta_tal: (BLOCK + LA_F + 2)
        # bilder). Kortare reaktioner ("Right, so...", "Ah, yeah...") fick vänta på rösten: bild efter 1,9-2,8 s i
        # stället för 0,2 s (generalrepet 2026-12-06). Fylls ut med tystnad, som den lilla pausen före svaret.
        # Hela block (2026-12-06, mat_hack.py): ansiktet ritar N block först när det har 0,4*N + 0,28 s ljud (0,28 s
        # framförhållning). Med 0,84 s ritades bara första blocket, resten av reaktionen fastnade, fyllnaden trodde att
        # ljudet tagit slut efter 0,2 s och lade 1-2 s tystnad framför rösten: luckan efter "Hmm, so...".
        n_block = max(1, -(-(len(pcm) - KVITTO_LA) // KVITTO_BLOCK))
        pcm = np.concatenate([pcm, np.zeros(max(0, n_block * KVITTO_BLOCK + KVITTO_LA - len(pcm)), np.int16)])
        KVITTON.setdefault((k["sprak"], k["sort"]), []).append({"text": k["text"], "pcm": pcm.astype("<i2").tobytes()})
    print(f"reaktioner: {sum(len(v) for v in KVITTON.values())} förinspelade", flush=True)


SKRATT: list = []  # riktiga skratt i Robins röst (twin/voice/ljud/skratt/skratt_*.wav), PCM 24 kHz
SKRATT_START = re.compile(r"^\s*((ha){2,}|ha ha( ha)*|(he){2,}|hah)\b[!.,…]*\s*", re.I)


def ladda_skratt():
    """SKRATT: [(pcm, repris)]. Helst Robins äkta skratt ur videon (akta_N.wav, twin/avatarforcing/skratt_data.py):
    ljudet klipps aldrig, för ansiktet spelar hans riktiga rörelse för exakt de bildrutorna (repris). Finns de inte
    används de inlästa (skratt_N.wav) med den ritade skrattgesten, som förut."""
    import wave
    import numpy as np
    for f in sorted((REPO / "twin" / "voice" / "ljud" / "skratt").glob("akta_*.wav")):
        with wave.open(str(f)) as w:
            if w.getframerate() == 24000:
                SKRATT.append((w.readframes(w.getnframes()), f.stem))
    if SKRATT:
        print(f"skratt: {len(SKRATT)} äkta (ljud och rörelse ur videon)", flush=True)
        return
    for f in sorted((REPO / "twin" / "voice" / "ljud" / "skratt").glob("skratt_*.wav")):
        with wave.open(str(f)) as w:
            if w.getframerate() != 24000:
                continue
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        tal = np.flatnonzero(np.abs(pcm) > 700)
        if len(tal):
            pcm = pcm[max(0, tal[0] - 1440):min(len(pcm), tal[-1] + 2400)]
        SKRATT.append((pcm.astype("<i2").tobytes(), None))


def valj_kvitto(text: str, sprak: str | None) -> dict | None:
    """Samma val för samma text (den spekulativa starten och /api/rt måste välja samma), eller None för korta repliker
    ("Hej!", "Tack"): där vore ett "Hmm." konstigt."""
    t = (text or "").strip()
    if os.environ.get("TWIN_KVITTON") == "0":  # av (t ex i inspelade demos, där svaret ändå kommer på under en sekund)
        return None
    if len(t.split()) < 4 or not KVITTON:
        return None
    sort = "visar" if KVITTO_VISAR.search(t) else "fraga" if KVITTO_FRAGA.search(t) else "pastaende"
    lista = KVITTON.get((sprak or "sv", sort)) or KVITTON.get((sprak or "sv", "fraga"))
    if not lista:
        return None
    import hashlib
    i = int(hashlib.sha1(t.lower().encode("utf-8")).hexdigest(), 16) % len(lista)
    # inte samma reaktion som i de två senaste svaren (demot 2026-12-06: "Right, so..." sex gånger av tio). Listan
    # uppdateras först när /api/rt valt, så den spekulativa starten och /api/rt väljer fortfarande samma.
    for _ in range(len(lista)):
        if lista[i]["text"] not in KVITTO_SENASTE:
            break
        i = (i + 1) % len(lista)
    return {**lista[i], "gest": KVITTO_GEST[sort], "sort": sort}


KVITTO_SENASTE: list = []  # de fyra senast spelade reaktionerna (två före 2026-12-07)

VISAS_MARGINAL_S = 0.10  # ansiktets första block, vägen till webbläsaren och schemaläggningen
TYST_MAX_S = 0.4  # längsta tystnad i röstens ljud (mellan meningar och vid komman)


def kapa_tystnad(pcm: bytes, tyst: dict) -> bytes:
    """Tar bort tystnad utöver TYST_MAX_S ur röstens ljud (24 kHz int16), räknat över bitarna och fraserna: VoxCPM
    gjorde ibland 0,7-1,6 s paus mitt i ett svar, och mötet hörde det som ett hack (mat_hack.py 2026-12-06)."""
    import numpy as np
    a = np.frombuffer(pcm, np.int16)
    hop = 240  # 10 ms
    n = len(a) // hop
    if n == 0:
        return pcm
    rms = np.sqrt((a[: n * hop].astype(np.float32).reshape(n, hop) ** 2).mean(axis=1))
    maxn = int(TYST_MAX_S * 100)
    behall = []
    for i in range(n):
        if rms[i] < 300:
            tyst["n"] += 1
            if tyst["n"] > maxn:
                continue
        else:
            tyst["n"] = 0
        behall.append(a[i * hop:(i + 1) * hop])
    behall.append(a[n * hop:])
    return np.concatenate(behall).astype("<i2").tobytes() if behall else b""

# ---------------- frasdelningen ----------------
class Fraser:
    """Delar hjärnans text i fraser för rösten. Samma för svaret och för rösten i förväg, så att de får samma första fras."""

    def __init__(self):
        self.buf, self.short, self.sent_first = "", "", False

    def feed(self, part: str) -> list[str]:
        self.buf += part
        ut = []
        if "<" in self.buf and ">" not in self.buf.rsplit("<", 1)[1]:  # en tagg har börjat men inte slutat
            return ut
        # Varje fras blir en egen röstgenerering, och tonfallet börjar om. Delades första frasen efter fyra
        # ord ("Det verkar som att" | "det inte går ...") lät det hackigt och robotaktigt. Nu: vänta in första
        # skiljetecknet (ord-gränsen bara efter 14 ord), och slå ihop väldigt korta meningar ("Elton.").
        if not self.sent_first:
            # VoxCPM2 (fortsätter Robins referens) låter naturligt även med en kort första bit: dela vid
            # första skiljetecknet eller efter 7 ord (Chatterbox lät hackigt under 14 ord)
            m = re.search(r"^(.{6,}?[,.!?…:])\s", self.buf) or re.search(r"^((?:\S+\s+){6}\S+)\s", self.buf)
            if m:
                # det som väntar i short ("Hej!", för kort för att vara första fras) kommer FÖRST: förut
                # skickades nästa mening före och det blev "Vad kul att du kom fram! Hej!"
                ut.append((self.short + " " + m.group(1)).strip())
                self.buf, self.sent_first, self.short = self.buf[m.end():], True, ""
        while (m := SENTENCE_END.match(self.buf)) and len(m.group(1)) > 3:
            self.short = (self.short + " " + m.group(1)).strip()
            self.buf = self.buf[m.end():]
            if len(self.short) >= 28:
                ut.append(self.short)
                self.short = ""
        return ut

    def rest(self) -> str:
        return (self.short + " " + self.buf).strip()


def upplast_text(piece: str, sprak: str | None) -> str:
    # siffror som ord på svarets språk (VoxCPM läste "5090" på svenska i engelska svar), talord.py
    # tankstreck: VoxCPM gjorde 1-1,6 s paus vid "—" (mat_hack.py 2026-12-06); läses som ett kommatecken
    return talord.skriv(re.sub(r"\s*[—–]\s*|\s+-\s+", ", ", piece), sprak)


# TWIN_HALL_MS: hjärnan vilar medan rösten räknar fram första ljudet (högst så länge), så att rösten får kortet för sig
# själv. Motorns POST /v1/hold; en motor utan den svarar 404 och då är det som förut.
HALL_MS = int(os.environ.get("TWIN_HALL_MS", "0"))
HALL_TRAD = threading.local()


def hall(ms: int):
    if not HALL_MS:
        return
    import http.client
    for _ in range(2):  # en stängd anslutning öppnas om en gång
        c = getattr(HALL_TRAD, "c", None)
        try:
            if c is None:
                c = HALL_TRAD.c = http.client.HTTPConnection("127.0.0.1", 1234, timeout=1)
            c.request("POST", f"/v1/hold?ms={ms}", b"")
            c.getresponse().read()
            return
        except (http.client.HTTPException, OSError):
            HALL_TRAD.c = None


FORSTA_BYTE = 22080  # 0,46 s ljud (24 kHz, 16 bitar): ansiktets första block behöver 0,44 (AF_FORSTA_ALLA)


def utan_tyst_start(pcm: bytes, kvar_ms: int = 20) -> bytes:
    """Ljudet utan tystnaden i början (10 ms-rutor under -50 dB; andetag är starkare och blir kvar). Bara tystnad: tomt."""
    import numpy as np
    x = np.frombuffer(pcm[:len(pcm) // 2 * 2], np.int16).astype(np.float32)
    n = len(x) // 240
    if not n:
        return pcm
    hors = np.flatnonzero(np.sqrt((x[:n * 240].reshape(n, 240) ** 2).mean(1)) > 100)
    return pcm[max(0, int(hors[0]) * 240 - kvar_ms * 24) * 2:] if len(hors) else b""


# Medan rösten räknar fram svarets första ljud väntar lyssnarbilderna: webbläsaren har ~0,5 s bilder i kön, och de som
# ritas nu släpps ändå när talet börjar (k_fran). TWIN_LYSSNA_VANTA: högst så många sekunder, 0 = av.
LYSSNA_VANTA_S = float(os.environ.get("TWIN_LYSSNA_VANTA", "0"))
ROST_FORST: set = set()


def lyssna_vanta(h):
    """h: anslutningens handler. Väntar högst en gång per sekund, så att kön aldrig töms av flera kastade svar i rad."""
    if not (LYSSNA_VANTA_S and ROST_FORST) or time.perf_counter() - getattr(h, "_vantade", 0) < 1.0:
        return
    slut = time.perf_counter() + LYSSNA_VANTA_S
    while ROST_FORST and time.perf_counter() < slut:
        time.sleep(0.005)
    h._vantade = time.perf_counter()


class RostFore:
    """Första frasens ljud, räknat innan turen är slut. Används bara om svaret ber om exakt samma text och humör."""

    def __init__(self, text: str, humor: str, efter: "RostFore | None" = None, far=None):
        self.far = far  # väntar tills rösten får börja; False: svaret kastades
        self.n, self.racker = 0, None
        self.efter = efter  # frasen före: rösten tar en i taget
        self.nyckel, self.bitar_, self.klar, self.stopp = (humor, text), [], False, False
        self.cond, self.t0, self.forsta = threading.Condition(), time.perf_counter(), None
        threading.Thread(target=self._kor, daemon=True, name="rostfore").start()

    def _kor(self):
        import http.client
        import struct
        import urllib.parse
        vu = urllib.parse.urlparse(TTS_URL)
        c = http.client.HTTPConnection(vu.hostname, vu.port, timeout=60)
        if self.efter:
            with self.efter.cond:
                self.efter.cond.wait_for(lambda: self.efter.klar)
        try:
            if self.stopp or (self.far and not self.far()):
                return
            if self.efter is None:  # bara första frasen: sedan behövs hjärnans nästa ord
                ROST_FORST.add(self)
                hall(HALL_MS)
            c.request("POST", "/say_stream?humor=" + self.nyckel[0], self.nyckel[1].encode("utf-8"))
            r = c.getresponse()
            while not self.stopp and len(h := r.read(4)) == 4:
                pcm = r.read(struct.unpack("<I", h)[0])
                if self.efter is None and self.n < FORSTA_BYTE <= self.n + len(pcm):  # ansiktets första block räcker nu
                    ROST_FORST.discard(self)
                    hall(0)
                with self.cond:
                    self.forsta = self.forsta or time.perf_counter() - self.t0
                    self.bitar_.append(pcm)
                    self.cond.notify_all()
                    self.n += len(pcm)
                    if self.n >= 28800 and not self.racker:  # 0,6 s: ansiktets första block
                        self.racker = time.perf_counter() - self.t0
        except (http.client.HTTPException, OSError) as e:
            print("rösten i förväg:", type(e).__name__, e, flush=True)
        finally:
            ROST_FORST.discard(self)
            if self.efter is None and self.n < FORSTA_BYTE:  # en kort fras, eller avbruten: hjärnan får fortsätta
                hall(0)
            c.close()
            with self.cond:
                self.klar = True
                self.cond.notify_all()

    def avbryt(self):
        self.stopp = True

    def bitar(self):
        i = 0
        while True:
            with self.cond:
                self.cond.wait_for(lambda: i < len(self.bitar_) or self.klar)
                if i >= len(self.bitar_):
                    return
                b = self.bitar_[i]
            i += 1
            yield b


def minne_steg(m: dict | None) -> dict | None:
    return {**{k: v for k, v in m.items() if k != "t"}, "sedan": round((time.perf_counter() - m["t"]) * 1000)} if m else None


class SpekKastad(Exception):
    pass


# TWIN_FORE=1: svar i förväg även i appen: hjärnan och rösten börjar efter FORE_MS tystnad. Inget sparas och inga verktyg
# körs förrän turen är slut och /api/rt tar svaret (twin.vakta, twin.uppskjutet).
FORE = os.environ.get("TWIN_FORE", "0") == "1"
FORE_MS = int(os.environ.get("TWIN_FORE_MS", "60"))
FORE_TECKEN = 25
FORE_ROST_TYST = os.environ.get("TWIN_FORE_ROST_TYST", "0") == "1"  # rösten i förväg väntar tills personen tystnat
FORE_STABIL = os.environ.get("TWIN_FORE_STABIL", "1") == "1"
FORE_GRUND = os.environ.get("TWIN_FORE_GRUND", "1") == "1"  # förinläsningen läser bara grunden: svaren i förväg läser resten
FORE_ORORT = {"con", "client", "memory", "tools", "forlasare", "camera", "kanal", "verktyg", "vakta", "uppskjutet", "avbruten", "_varm"}
SENAST_VEM = {"v": "robin"}  # den appen senast svarade: gissningen för nästa svar i förväg (fel gissning: det kastas)

# ---------------- spekulativ start ----------------
# Hjärnan börjar svara när talet tystnat SPEK_MS och tolkningen hunnit ikapp, alltså innan pausen räknas som slut
# (PAUSE_MS). Blir turen klar med samma text tar /api/rt över det som redan är räknat; pratar personen vidare, eller
# blir det en annan text, kastas svaret och det som hann sparas i samtalet tas bort (under tvillingens lås, så inget
# annat svar hinner emellan). Bara när lyssnaren ber om det (?spek=1, mötesroboten).
SPEK_MS = int(os.environ.get("TWIN_SPEK_MS", "250"))
SPEK_VANTA_S = 6.0  # så länge ett färdigt men inte övertaget svar väntar på /api/rt innan det kastas
SPEK_LOGG = os.environ.get("TWIN_SPEK_LOGG", "0") == "1"  # felsökning: varje kastat svar i loggen
SPEK_SID: dict = {}  # lyssningssession -> Spek
SPEK_LAS = threading.Lock()


# Artighetsord sist ändrar inte frågan: svaret på "Kan du förklara bråk?" gäller när det blir "... bråk för mig?". Bara i
# appens svar i förväg, och bara när minst tre ord är kvar.
ARTIGT = re.compile(r"(?:[\s,]+(?:tack|snälla|då|för mig|åt mig|är du snäll|please|for me))+[\s.?!]*$", re.I)


BER = re.compile(r"^(?:hej\W+|okej\W+)?(?:(?:kan|kunde|skulle|vill) du|can you|could you)\b", re.I)


def minst_ord(text: str) -> int:
    """En uppmaning är hel på två ord ("Förklara tallinjen", "Släck kontoret"), annars krävs tre."""
    return 2 if lyssna.UPPMANING.match(text or "") and not BER.match(text or "") else 3


def utan_artigt(text: str) -> str:
    if not (BER.match(text or "") or lyssna.UPPMANING.match(text or "")):  # "Vad har du för mig?" är en annan fråga
        return text
    kort = ARTIGT.sub("", text or "")
    return kort if len(kort.split()) >= minst_ord(kort) else text


def spek_nyckel(text: str, who: str, kanal: str | None, sprak: str | None) -> str:
    if FORE and not kanal:
        text = utan_artigt(text)
    t = re.sub(r"[^\w]+", "", (text or "").lower())  # utan mellanslag: "i morgon" och "imorgon" är samma fråga
    return f"{(who or 'robin').lower()}|{kanal or ''}|{sprak or 'sv'}|{t}"


class Spek:
    def __init__(self, text: str, who: str, kanal: str | None, sprak: str | None, test: bool = False, tyst: bool = False):
        self.tyst = tyst or not FORE_ROST_TYST  # personen har tystnat: först då börjar rösten (hälften av svaren mitt i talet kastas)
        self.test, self.fore = test, FORE and not kanal
        self.roster: list[RostFore] = []  # de första frasernas ljud
        self.rost_slut = False  # inga fler fraser i förväg (de som finns räcker, eller /api/rt läser själv)
        self.text, self.who, self.kanal, self.sprak = text, who, kanal, sprak
        self.nyckel = spek_nyckel(text, who, kanal, sprak)
        self.events: list[tuple] = []
        self.cond = threading.Condition()
        self.klar = self.stopp = self.tagen = False
        self.brutet = False  # taget av /api/rt men sedan avbrutet av personen
        self.rad_fore = None  # sista raden i samtalet före det här svaret (bara när raderna sparas direkt)
        self.fel: Exception | None = None
        self.t0 = time.perf_counter()
        self.t_stopp = None
        self.minne = self.syn = None  # minnessökningen och bilden för det här svaret (Memory.rapport)
        self.tider: dict = {}
        threading.Thread(target=self._kor, daemon=True, name="spek").start()

    def ar_tyst(self):
        with self.cond:
            if not self.tyst:
                self.tyst = True
                self.cond.notify_all()

    def rosten_far(self) -> bool:
        with self.cond:
            self.cond.wait_for(lambda: self.tyst or self.tagen or self.stopp, timeout=SPEK_VANTA_S)
            return not self.stopp

    def _put(self, ev):
        with self.cond:
            self.events.append(ev)
            self.cond.notify_all()

    def _vakta(self, twin):
        """Väntar tills svaret används. Kastas det avbryts det här, innan något har gjorts."""
        with self.cond:
            self.cond.wait_for(lambda: self.tagen or self.stopp, timeout=SPEK_VANTA_S)
            if not self.tagen:
                self.stopp = True
                raise SpekKastad()
            if self.brutet:  # avbrutet innan något gjorts ("släck" ... "nej, vänta"): gör det inte
                raise SpekKastad()
        self._slapp(twin)

    @staticmethod
    def _slapp(twin):
        """Svaret används: skriv det som väntat, och kör resten som vanligt."""
        vantat = twin.uppskjutet or []
        twin.uppskjutet = twin.memory.uppskjutet = twin.vakta = twin.avbruten = None
        for f in vantat:
            try:
                f()
            except Exception as e:  # noqa: BLE001
                print("spek: uppskjuten skrivning:", type(e).__name__, e, flush=True)

    def _kor_fore(self, twin, lock):
        """I appen: hela tvillingen, men utan att något görs eller sparas förrän /api/rt har tagit svaret."""
        with lock:
            if self.stopp:
                return
            twin.camera, twin.ssp_hander = dict(kamera(None, twin.listener)), ssp_hander()
            minns = {k: v for k, v in twin.__dict__.items() if k not in FORE_ORORT}
            twin.uppskjutet = twin.memory.uppskjutet = []
            twin.vakta = lambda: self._vakta(twin)
            twin.avbruten = lambda: self.brutet or (self.stopp and not self.tagen)
            twin.memory.rapport = lambda m: setattr(self, "syn" if "bredd" in m else "minne", m)
            self.tider["las"] = time.perf_counter() - self.t0
            gen = twin.reply(self.text, sprak=self.sprak, on_tool=lambda n, a, r: self._put(("tool", n, a, r)))
            fraser = Fraser()
            try:
                for part in gen:
                    self.tider.setdefault("forsta", time.perf_counter() - self.t0)
                    if (self.brutet and twin.avbruten) or (self.stopp and not self.tagen):  # (ett verktyg som körts: låt svaret sparas)
                        break
                    for f in fraser.feed(part):
                        self._rosta(f, twin)
                    self._put(("part", part))
                if not self.stopp and fraser.rest():
                    self._rosta(fraser.rest(), twin)
            except SpekKastad:
                pass
            except Exception as e:  # noqa: BLE001
                self.fel = e
            finally:
                gen.close()
                twin.memory.rapport = None
                self.tider["klar"] = time.perf_counter() - self.t0
                if SPEK_LOGG and self.stopp and not self.tagen:
                    print(f"KASTAT: levde {time.perf_counter() - self.t0:.3f} s, stopp vid {(self.t_stopp or 0) - self.t0:.3f}, "
                          f"lås {self.tider.get('las', 0):.3f}, röst {len(self.roster)}: {self.text[:50]!r}", flush=True)
                self.tider.update(getattr(twin, "tider", {}) or {})
                with self.cond:
                    self.klar = True
                    self.cond.notify_all()
                    self.cond.wait_for(lambda: self.tagen or self.stopp, timeout=SPEK_VANTA_S)
                    kasta = not self.tagen
                    self.stopp = self.stopp or kasta
                if kasta:
                    twin.uppskjutet = twin.memory.uppskjutet = twin.vakta = twin.avbruten = None
                    for k in [k for k in twin.__dict__ if k not in minns and k not in FORE_ORORT]:
                        del twin.__dict__[k]
                    twin.__dict__.update(minns)
                    for r in self.roster:
                        r.avbryt()
                    print(f"svar i förväg: kastade {self.text[:50]!r}", flush=True)
                else:
                    self._slapp(twin)

    def _rosta(self, fras: str, twin):
        """De första fraserna (minst FORE_TECKEN tecken) till rösten, med samma rensning som i /api/rt (blir en fras ändå
        en annan används ljudet inte). En kort första fras ("Ja,") räcker inte till ansiktets första block."""
        if not LAS_ROST_NEUTRAL or self.rost_slut:
            return
        p = strip_tags(fras)[0].strip()
        if (m := INSMICKER.match(p)) or ((m := SKRATT_START.match(p)) and SKRATT):
            p = p[m.end():].strip()
            p = p[:1].upper() + p[1:]
        if re.search(r"\w", p):
            self.tider.setdefault("fras", time.perf_counter() - self.t0)
            r = RostFore(upplast_text(p, self.sprak or getattr(twin, "_sprak_nu", None)), "neutral",
                         self.roster[-1] if self.roster else None, self.rosten_far)
            with self.cond:
                if self.rost_slut or self.stopp:
                    r.avbryt()
                    return
                self.roster.append(r)
                self.rost_slut = sum(len(x.nyckel[1]) for x in self.roster) >= FORE_TECKEN

    def rost_for(self, nyckel: tuple, i: int) -> "RostFore | None":
        """Ljudet för svarets fras nummer i, om den räknades i förväg. Annars läser /api/rt själv härifrån."""
        with self.cond:
            if i < len(self.roster) and self.roster[i].nyckel == nyckel:
                return self.roster[i]
            self.rost_slut = True
            for r in self.roster[i:]:
                r.avbryt()
            return None

    def _kor(self):
        twin, lock = twin_for(self.who, self.test, self.kanal)
        if self.fore:
            with RT_AKTIVA_LAS:
                RT_AKTIVA[0] += 1
            try:
                return self._kor_fore(twin, lock)
            finally:
                with self.cond:
                    self.klar = True
                    self.cond.notify_all()
                with RT_AKTIVA_LAS:
                    RT_AKTIVA[0] -= 1
        with RT_AKTIVA_LAS:
            RT_AKTIVA[0] += 1
        try:
            if twin.verktyg != set():  # bara kanaler utan verktyg: ett kastat svar får aldrig ha tänt en lampa
                self.stopp = True
                with self.cond:
                    self.klar = True
                    self.cond.notify_all()
                return
            with lock:
                twin.camera = dict(kamera(self.kanal))  # mötets färska bild (roboten skickar en var 1,5:e s)
                fore = twin.con.execute("SELECT COALESCE(MAX(id), 0) FROM samtal").fetchone()[0]
                self.rad_fore = fore
                senast = dict(getattr(twin, "_senast", {}) or {})
                kv = valj_kvitto(self.text, self.sprak)  # samma reaktion som /api/rt kommer att spela
                gen = twin.reply(self.text, sprak=self.sprak, on_tool=lambda n, a, r: self._put(("tool", n, a, r)),
                                 redan_sagt=kv["text"] if kv else None)
                try:
                    for part in gen:
                        self.tider.setdefault("forsta", time.perf_counter() - self.t0)
                        self._put(("part", part))
                        if self.brutet or (self.stopp and not self.tagen):
                            break
                except Exception as e:  # noqa: BLE001
                    self.fel = e
                finally:
                    gen.close()
                    self.tider["klar"] = time.perf_counter() - self.t0
                    self.tider.update(getattr(twin, "tider", {}) or {})
                    with self.cond:
                        self.klar = True
                        self.cond.notify_all()
                # vänta (med låset) tills /api/rt tar över eller svaret kastas
                with self.cond:
                    self.cond.wait_for(lambda: self.tagen or self.stopp, timeout=SPEK_VANTA_S)
                    kasta = not self.tagen
                    self.stopp = self.stopp or kasta
                if kasta:
                    twin.con.execute("DELETE FROM samtal WHERE id > ? AND person = ?", (fore, twin.listener))
                    twin.con.commit()
                    twin._senast = senast
                    print(f"spek: kastade {self.text[:50]!r} (första ordet efter {self.tider.get('forsta', -1):.2f} s)", flush=True)
        finally:
            with RT_AKTIVA_LAS:
                RT_AKTIVA[0] -= 1

    def avbryt(self):
        with self.cond:
            if not self.tagen:
                self.stopp, self.t_stopp = True, time.perf_counter()
                for r in self.roster:
                    r.avbryt()
                self.cond.notify_all()

    def bryt(self):
        """Personen avbröt ett svar som redan används: hjärnan slutar skriva och nästa fråga slipper vänta på låset."""
        with self.cond:
            self.brutet = self.rost_slut = True
            for r in self.roster:
                r.avbryt()
            self.cond.notify_all()

    def vanta_klar(self, s: float) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: self.klar, timeout=s)

    def ta(self) -> bool:
        with self.cond:
            if self.stopp:
                return False
            self.tagen = True
            self.cond.notify_all()
            return True

    def strom(self):
        """Händelserna i ordning: det som redan är räknat direkt, resten när det kommer."""
        i = 0
        while True:
            with self.cond:
                self.cond.wait_for(lambda: i < len(self.events) or self.klar)
                if i < len(self.events):
                    ev = self.events[i]
                    i += 1
                elif self.fel:
                    raise self.fel
                else:
                    return
            yield ev


def fore_lyssna(sid: str, sess, part: str, nu, who: str, sprak: str | None, test: bool, tyst_ms: float):
    """Appen (med SPEK_LAS): så fort texten ser ut som en hel mening börjar svaret räknas, även medan personen pratar.
    Taltolken har hela texten ~0,18 s innan sista ordet är slut. Ändras orden kastas svaret."""
    text = sess.kandidat(part)
    nyckel = spek_nyckel(text, who, None, sprak)
    if nu and nu.nyckel == nyckel and not nu.stopp:
        return
    if nu:
        nu.avbryt()
        SPEK_SID.pop(sid, None)
    # ser meningen oavslutad ut väntar turen ändå 1,6 s; gäller frågan att se behövs bilden som kommer med /api/rt
    hel = part.rstrip()[-1:] in ("?", ".", "!") and not lyssna.looks_unfinished(part)
    # en fråga direkt; ett påstående när två tolkningar i rad är ense (halva meningar får ofta en punkt)
    samma, sess.fore_forra = getattr(sess, "fore_forra", None) == nyckel, nyckel
    if FORE_STABIL and not samma and not part.rstrip().endswith("?"):
        hel = False
    # Mitt i talet bara från tre ord ("Kan du?" och "Förklara." är oftast början på något); efter en ensam hälsning väntar
    # turen ändå länge och det kommer nästan alltid mer.
    if lyssna.HALSNING.match(part) and tyst_ms < 200:
        return
    if (hel and len(part.split()) >= minst_ord(part)) or (tyst_ms >= FORE_MS and part.split() and not lyssna.looks_unfinished(part)):
        if not SEE.search(text):
            SPEK_SID[sid] = Spek(text, who, None, sprak, test, tyst=tyst_ms > 0)
            sess.utkast = getattr(sess, "utkast", []) + [SPEK_SID[sid]]  # demopanelen


def spek_lyssna(sid: str, sess, st: dict, who: str, kanal: str | None, test: bool = False):
    """Anropas för varje lyssnarbit: startar, behåller eller avbryter sessionens spekulativa svar."""
    fore = FORE and not kanal
    grans, minst = SPEK_MS, 3
    with SPEK_LAS:
        nu = SPEK_SID.get(sid)
        if st["state"] == "noise":
            if nu:
                nu.avbryt()
                SPEK_SID.pop(sid, None)
            return
        if st["state"] == "done":
            if nu and nu.nyckel != spek_nyckel(st.get("text", ""), who, kanal, st.get("sprak")):
                print(f"spek: annan text vid klar: {nu.nyckel!r} != "
                      f"{spek_nyckel(st.get('text', ''), who, kanal, st.get('sprak'))!r}", flush=True)
                nu.avbryt()  # en annan text än den som räknades
                SPEK_SID.pop(sid, None)
            return  # står kvar i SPEK_SID tills /api/rt tar den (eller den kastas av sig själv)
        part = st.get("partial") or ""
        if fore:
            if nu and st.get("tystnad_ms", 0) > 0:
                nu.ar_tyst()
            return fore_lyssna(sid, sess, part, nu, who, st.get("sprak"), test, st.get("tystnad_ms", 0))
        if st.get("tystnad_ms", 0) < grans or not st.get("tackt") or len(part.split()) < minst:
            if nu and st.get("tystnad_ms", 0) < grans:
                print(f"spek: pratar igen ({st.get('tystnad_ms', 0)} ms tystnad), avbryter {nu.text[:40]!r}", flush=True)
                nu.avbryt()  # pratar igen
                SPEK_SID.pop(sid, None)
            return
        text = sess.kandidat(part)
        nyckel = spek_nyckel(text, who, kanal, st.get("sprak"))
        if nu and nu.nyckel == nyckel and not nu.stopp:
            return
        if nu:
            nu.avbryt()
        SPEK_SID[sid] = Spek(text, who, kanal, st.get("sprak"), test)


def spek_ta(text: str, who: str, kanal: str | None, sprak: str | None, test: bool = False):
    nyckel = spek_nyckel(text, who, kanal, sprak)
    with SPEK_LAS:
        for sid, s in list(SPEK_SID.items()):
            if s.nyckel == nyckel and s.test == test:
                SPEK_SID.pop(sid, None)
                return s if s.ta() else None
            if s.klar and time.perf_counter() - s.t0 > SPEK_VANTA_S:
                SPEK_SID.pop(sid, None)
        # Ingen spekulation räknade på den här texten. En som räknar på en annan text för samma person håller hjärnans
        # lås tills den skrivit klart och sedan väntat SPEK_VANTA_S: frågan som fortsatte efter en paus ("Any last
        # words before I hang up, Robin? ... Or whoever you are.", sammanslagen av mötesroboten) fick då vänta 6,6 s
        # tyst på sitt svar (Meet-demon 2026-12-07). Den avbryts nu direkt.
        for sid, s in list(SPEK_SID.items()):
            if (s.who, s.kanal) == (who, kanal) and not s.tagen:
                print(f"spek: annan text i /api/rt, avbryter {s.text[:40]!r}", flush=True)
                s.avbryt()
                SPEK_SID.pop(sid, None)
    return None
# Senaste kamerabilden per kanal ("app" eller "meet"), bara i minnet; hjärnan tittar på den när frågan gäller att se.
# Förut en enda global bild: en främling i Meet som frågade "what do you see?" kunde få appens köksbild (repoanalysen).
CAMERAS: dict = {}
CAMERA = CAMERAS.setdefault("app", {"jpg": None, "t": 0.0})  # appens (äldre namn)


def kamera(kanal: str | None, vem: str | None = None) -> dict:
    """"visad": den offentliga demon i appen ser bara bilden som demosidan visar, aldrig hemmets kamera."""
    if kanal not in KANALER and vem == "publik":
        return CAMERAS.setdefault("visad", {"jpg": None, "t": 0.0, "visad": True})
    return CAMERAS.setdefault(kanal if kanal in KANALER else "app", {"jpg": None, "t": 0.0})


# Vem som får prata med tvillingen i en begränsad kanal (Meet): alltid publik, utom de som uttryckligen tillåts
# (TWIN_MEET_VEM=penelope,...). Förut var mötesrobotens standard "gast", som fick hela personan med familjen.
MEET_TILLATNA = {v.strip().lower() for v in os.environ.get("TWIN_MEET_VEM", "").split(",") if v.strip()}


def vem_i_kanal(who: str | None, kanal: str | None) -> str:
    if kanal == "meet" and (who or "").lower() not in MEET_TILLATNA:
        return "publik"
    return who or "robin"

TOOL_LABELS = {
    "lagg_till_inkop": "🛒 La till på inköpslistan", "visa_inkopslista": "🛒 Tittade på inköpslistan",
    "bocka_av_inkop": "✅ Bockade av", "skapa_paminnelse": "⏰ Skapade en påminnelse",
    "visa_paminnelser": "⏰ Tittade på påminnelserna", "kom_ihag": "🧠 Kommer ihåg", "glom_minne": "🗑️ Glömde ett minne",
    "andra_minne": "✏️ Ändring av minne", "hemmet_status": "🏠 Kollade hemmet", "styr_hemmet": "🏠 Styrde hemmet", "barnens_schema": "🏫 Kollade schemat","starta_ovning": "🏋️ Startade en övning", "ovning_svar": "🏋️ Lärde mig",
    "rorelse": "🙂 Rörelse", "sten_sax_pase": "✊ Sten, sax, påse", "be_om_rostprov": "🎙️ Röstprov", "intervju_amne_klart": "📝 Lärde mig om",
}


class Handler(BaseHTTPRequestHandler):
    # Öppna anslutningar (HTTP/1.1): mötesroboten skickar en ljudbit var 64:e ms och hämtar lyssnarbilder hela
    # tiden. Med HTTP/1.0 öppnades en ny anslutning per anrop: 0,7 ms i median men ~16 ms i vart tjugonde anrop på
    # Windows (uppmätt 2026-12-07; en öppen anslutning mot llama-server: 0,08 ms, p95 0,15 ms). Svar utan
    # Content-Length (strömmarna /api/rt och /api/chat) stänger anslutningen som förut.
    protocol_version = "HTTP/1.1"
    timeout = 120  # en tyst öppen anslutning släpper sin tråd efter två minuter

    def log_message(self, fmt, *args):
        pass

    def send_response(self, code, message=None):
        self._har_langd, self._svarat = False, True
        super().send_response(code, message)

    def send_header(self, keyword, value):
        if keyword.lower() == "content-length":
            self._har_langd = True
        super().send_header(keyword, value)

    def end_headers(self):
        if not getattr(self, "_har_langd", False):
            super().send_header("Connection", "close")  # (sätter också close_connection)
        super().end_headers()

    def handle_one_request(self):
        self._svarat = False
        super().handle_one_request()
        if not self._svarat:  # inget svar skickat: stäng, annars väntar klienten för evigt på en öppen anslutning
            self.close_connection = True

    def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def betrodd(self) -> bool:
        """Datorn själv, eller en parad enhet (kakan med appens nyckel)."""
        if self.client_address[0] in ("127.0.0.1", "::1"):
            return True
        return f"tvilling_nyckel={app_nyckel()}" in (self.headers.get("Cookie") or "")

    def _vakt_hemnat(self, p: str, q: dict) -> bool:
        """Parning och spärren. True om anropet redan är besvarat."""
        if p == "/parkod" and self.client_address[0] in ("127.0.0.1", "::1"):
            html = (f"<!doctype html><meta charset=utf-8><title>Para en enhet</title><body style='font:20px sans-serif;"
                    f"padding:40px'><h1>Para en enhet med tvillingen</h1><p>Öppna på mobilen eller laptopen:</p>"
                    f"<p><code>https://&lt;datorns adress&gt;:{PORT}/para?kod={PARKOD}</code></p>"
                    f"<p>Koden gäller tills appen startas om.</p>")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return True
        if p == "/para":
            if secrets.compare_digest(q.get("kod", [""])[0], PARKOD):
                self.send_response(302)
                self.send_header("Set-Cookie", f"tvilling_nyckel={app_nyckel()}; Max-Age=31536000; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Location", "/")
                self.end_headers()
                print(f"hemnätet: {self.client_address[0]} parad", flush=True)
            else:
                self._send(403, "Fel kod. Koden står på datorn: http://127.0.0.1:%d/parkod".encode("utf-8") % PORT,
                           "text/plain; charset=utf-8")
            return True
        if not self.betrodd() and p.startswith(PRIVATA_VAGAR):
            self._send(403, "Enheten är inte parad med tvillingen (/para?kod=...).".encode("utf-8"), "text/plain; charset=utf-8")
            return True
        return False

    def do_GET(self):
        url = urlparse(self.path)
        p = url.path
        if self._vakt_hemnat(p, parse_qs(url.query)):
            return
        if p in ("/", "/index.html") and (info := face_info()):  # riktig video av Robin
            html = (HERE / "live.html").read_text(encoding="utf-8").replace("__FRAMES__", str(info["frames"]))
            overlay = (HERE / "app.html").read_text(encoding="utf-8")
            if parse_qs(url.query).get("panel") == ["1"]:  # demon: stegen och tiderna live bredvid ansiktet
                overlay = (HERE / "panel.html").read_text(encoding="utf-8") + overlay
            return self._send(200, html.replace("</body>", overlay + "\n</body>").encode("utf-8"), "text/html; charset=utf-8")
        if p in ("/", "/index.html"):
            if not (PRIVATE / "model.json").exists():
                return self._send(200, (HERE / "saknar_foto.html").read_bytes(), "text/html; charset=utf-8")
            html = (TWIN / "index.html").read_text(encoding="utf-8")
            overlay = (HERE / "app.html").read_text(encoding="utf-8")
            html = html.replace("</body>", overlay + "\n</body>")
            return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        if p == "/hjarna3d.js":  # demopanelens hjärna
            return self._send(200, (HERE / "hjarna3d.js").read_bytes(), "text/javascript; charset=utf-8")
        if p == "/demo/sam.json":  # demovideon: Sams inlästa repliker (demo_sam.py)
            f = PRIVATE / "demo" / "sam_arkitektur.json"
            return self._send(200, f.read_bytes(), "application/json") if f.exists() else self._send(404, b"", "text/plain")
        if p == "/_ui":  # samtalslagret utan ansikte (för test), med en enkel nivåmätare i stället
            stub = (HERE / "ui_test.html").read_text(encoding="utf-8")
            overlay = (HERE / "app.html").read_text(encoding="utf-8")
            return self._send(200, stub.replace("</body>", overlay + "\n</body>").encode("utf-8"),
                              "text/html; charset=utf-8")
        if p in ("/model.json", "/photo.jpg", "/teeth.png"):
            f = PRIVATE / p[1:]
            if not f.exists():
                return self._send(404, b"", "text/plain")
            ctype = {"json": "application/json", "jpg": "image/jpeg", "png": "image/png"}[f.suffix[1:]]
            return self._send(200, f.read_bytes(), ctype)
        if p.startswith("/media/"):
            item = MEDIA.pop(p[7:], None)
            return self._send(200, *item) if item else self._send(404, b"", "text/plain")
        if p == "/api/redo":  # sidan väntar på uppvärmningen innan man kan prata; ?vakna=1 värmer efter en paus
            if parse_qs(url.query).get("vakna") and VARM["redo"] and time.time() - VARM["senast"] > VARM_PAUS:
                varm_upp()
            return self._send(200, json.dumps({"redo": VARM["redo"], "steg": VARM["steg"]}, ensure_ascii=False).encode("utf-8"),
                              "application/json")
        if p == "/face/info":  # gesterna och lyssnarreaktionernas längd (lyssnarläget i live.html)
            info = face_info()
            return self._send(200 if info else 503, json.dumps(info or {}).encode(), "application/json")
        if p == "/face/idle.mp4":  # tomgångsloopen från ansiktsservern
            # Med stöd för Range (206): utan det är videon inte sökbar i Chrome (seekable 0–0), och varje
            # idle.currentTime = X (övergången efter tal och lyssnarreaktioner) hamnade på bild 0, ett ryck.
            import re as _re
            import urllib.request
            with urllib.request.urlopen(FACE_URL + "/idle.mp4", timeout=10) as r:
                data = r.read()
            m = _re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if not m:
                return self._send(200, data, "video/mp4", {"Accept-Ranges": "bytes"})
            a = int(m.group(1)) if m.group(1) else max(0, len(data) - int(m.group(2) or 0))
            b = int(m.group(2)) if m.group(1) and m.group(2) else len(data) - 1
            b = min(b, len(data) - 1)
            return self._send(206, data[a:b + 1], "video/mp4",
                              {"Accept-Ranges": "bytes", "Content-Range": f"bytes {a}-{b}/{len(data)}"})
        if p == "/2d":  # gamla 2D-ansiktet
            html = (TWIN / "index.html").read_text(encoding="utf-8")
            overlay = (HERE / "app.html").read_text(encoding="utf-8")
            return self._send(200, html.replace("</body>", overlay + "\n</body>").encode("utf-8"), "text/html; charset=utf-8")
        if p == "/api/intervju":  # vad tvillingen har lärt sig och hur mycket röst som är insamlad
            from robin_brain import intervju
            twin, lock = twin_for("robin")
            with lock:
                st = intervju.status(twin.con)
            return self._send(200, json.dumps(st, ensure_ascii=False).encode("utf-8"), "application/json")
        if p in ("/halsa", "/api/halsa"):  # läget för alla tjänster (start_tvillingen.ps1 startar dem)
            h = halsa()
            if p == "/api/halsa":
                return self._send(200, json.dumps(h, ensure_ascii=False).encode("utf-8"), "application/json")
            return self._send(200, halsa_html(h).encode("utf-8"), "text/html; charset=utf-8")
        if p == "/api/status":
            return self._send(200, json.dumps({"stt": EARS.model is not None or (STROM and EARS.strom_finns())}).encode(), "application/json")
        if p == "/inspelning":  # inspelningsläget för mobilen (inspelning.py)
            return self._send(200, (HERE / "inspelning.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/traning":  # träningsrummet
            return self._send(200, (HERE / "traning.html").read_bytes(), "text/html; charset=utf-8")
        if p.startswith("/api/") and TRAIN:
            return self._train(TRAIN.get, p, parse_qs(url.query))
        self._send(404, b"", "text/plain")

    def _train(self, fn, *args):
        try:
            r = fn(*args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._send(500, json.dumps({"fel": f"{type(e).__name__}: {e}"}, ensure_ascii=False).encode("utf-8"),
                              "application/json")
        if r is None:
            return self._send(404, b"", "text/plain")
        code, obj = r if isinstance(r, tuple) else (200, r)
        return self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json")

    def do_POST(self):
        url = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        if self._vakt_hemnat(url.path, parse_qs(url.query)):
            return
        if url.path in ("/face/react", "/face/lyssna"):  # lyssnarläget: Ditto /react, Avatar Forcing /lyssna
            import urllib.request
            if url.path == "/face/lyssna":
                lyssna_vanta(self)
            try:
                import urllib.parse
                fq = parse_qs(url.query)
                extra = jpeg_for({"w": fq.get("skw", [""])[0], "h": fq.get("skh", [""])[0]}, self.client_address[0])
                query = url.query + ("&" + urllib.parse.urlencode(extra) if extra else "")
                # anslutningen till ansiktet hålls öppen per klientanslutning (roboten hämtar lyssnarbilder hela tiden)
                fu = urllib.parse.urlparse(FACE_URL)
                for forsok in (0, 1):
                    c = getattr(self, "_ansikte", None)
                    if c is None:
                        c = self._ansikte = http.client.HTTPConnection(fu.hostname, fu.port, timeout=5)
                    try:
                        c.request("POST", f"{url.path[5:]}?{query}", body,
                                  {"Content-Type": self.headers.get("Content-Type", "application/octet-stream")})
                        r = c.getresponse()
                        data = r.read()
                        break
                    except (http.client.HTTPException, OSError):
                        c.close()
                        self._ansikte = None
                        if forsok:
                            raise
                if r.status != 200:
                    return self._send(503, b"", "text/plain")
                return self._send(200, data, "application/octet-stream",
                                  {k: r.getheader(k) for k in ("X-Start", "X-Resume", "X-Frames", "X-K", "X-Lage")
                                   if r.getheader(k)})
            except Exception:
                return self._send(503, b"", "text/plain")
        if url.path == "/api/avbruten":  # avbrott (mötet: kanal, webbappen: svar): historiken får bara det som hann sägas
            req = json.loads((body or b"{}").decode("utf-8", "replace"))
            kan, sagt = req.get("kanal"), (req.get("sagt") or "").strip()
            with RT_AKTIVA_LAS:  # svaret slutar räkna röst, ansikte och hjärna nu
                for nk in RT_PAGAR.get(kan, []) if kan else []:
                    nk["v"] = True
                post = RT_SVAR.get(kan or f"svar:{req.get('svar')}")
                if post:
                    post["nerkopplad"]["v"] = True
            if not post:
                return self._send(200, b'{"ok": false}', "application/json")
            t_bryt = time.perf_counter()
            if post["spek"]:
                post["spek"].bryt()

            def klipp():  # när hjärnan har släppt låset (svaret är då sparat, eller stoppat)
                with post["lock"]:
                    print("avbruten:", klipp_svar(post, sagt), flush=True)
            threading.Thread(target=klipp, daemon=True).start()
            if req.get("panel"):  # hur lång tid det tog innan hjärna, röst och ansikte verkligen stod still
                stod = post["klar"].wait(3) and (not post["spek"] or post["spek"].vanta_klar(1))
                return self._send(200, json.dumps({"ok": True, "stopp_ms": round((time.perf_counter() - t_bryt) * 1000)
                                                   if stod else None}).encode(), "application/json")
            return self._send(200, b'{"ok": true}', "application/json")
        if url.path == "/api/kamera":  # mötesroboten: en färsk bild av den man pratar med (för synen), per kanal
            q_ = parse_qs(url.query)
            kamera(q_.get("kanal", [""])[0] or None, q_.get("vem", [None])[0]).update(jpg=body or None, t=time.time())
            return self._send(200, b"{}", "application/json")
        if url.path == "/api/ny_session":  # ett nytt möte: tvillingen i kanalen börjar om (historik, senaste replik)
            req = json.loads((body or b"{}").decode("utf-8", "replace"))
            kan = req.get("kanal")
            tw, lk = twin_for(vem_i_kanal(req.get("vem"), kan), False, kan)
            with lk:
                from datetime import datetime as _dt
                tw._skapad, tw._senast = _dt.now(), {}
            # Kanalens prompt in i hjärnans cache innan första frågan: uppvärmningen vid start kör hemmets prompt, så
            # mötets första svar fick räkna hela prompten (1,0-1,4 s till svar mot 0,7 för resten, repetition 15-16).
            # Ett spekulativt svar startas och kastas (inget sparas i historiken).
            def _varm_kanal(vem=vem_i_kanal(req.get("vem"), kan), kan=kan):
                try:
                    sp = Spek("Hello! Can you hear me?", vem, kan, "en")
                    with sp.cond:
                        sp.cond.wait_for(lambda: sp.events or sp.klar, timeout=20)
                    sp.avbryt()
                except Exception as e:  # noqa: BLE001
                    print("uppvärmning av kanalen:", e, flush=True)
            if kan:
                threading.Thread(target=_varm_kanal, daemon=True, name="varm-kanal").start()
            return self._send(200, b'{"ok": true}', "application/json")
        if url.path == "/api/face":  # kamerabild -> känner vi igen Robin?
            CAMERA.update(jpg=body, t=time.time())  # senaste kamerabilden (bara i minnet) för hjärnans syn
            r = identity_call("/identify_face", body) or {"face": False, "name": None, "is_robin": False}
            if r.get("name"):
                PRESENCE["name"], PRESENCE["t"] = r["name"], time.time()
            return self._send(200, json.dumps(r).encode(), "application/json")
        if url.path.startswith("/api/inspelning/"):  # mobilen spelar in avatarvideon (inspelning.py)
            import inspelning
            q = parse_qs(url.query)
            what = url.path.rsplit("/", 1)[1]
            if what == "koll":
                r = inspelning.koll(body)
            elif what == "bit":
                r = inspelning.bit(q["id"][0], int(q["n"][0]), q.get("typ", [""])[0], body)
            elif what == "klar":
                r = inspelning.klar(q["id"][0], json.loads((body or b"{}").decode("utf-8", "replace")))
            else:
                return self._send(404, b"", "text/plain")
            return self._send(200, json.dumps(r, ensure_ascii=False).encode("utf-8"), "application/json")
        if url.path == "/api/listen":  # strömmande lyssning (lyssna.py): PCM16 i bitar, servern avgör när du är klar
            q = parse_qs(url.query)
            sid = q.get("sid", [""])[0]
            sess = LISTEN.get(sid, int(q.get("sr", ["48000"])[0]))
            if q.get("sprak", [""])[0] in ("auto", "sv", "en", "de"):
                sess.sprak = q["sprak"][0]
            st = sess.add(body, q.get("final", ["0"])[0] == "1")
            if q.get("spek", ["0"])[0] == "1":  # spekulativ start (mötesroboten): hjärnan börjar under pausen
                try:
                    kan = q.get("kanal", [""])[0] or None
                    spek_lyssna(sid, sess, st, vem_i_kanal(q.get("vem", ["robin"])[0], kan), kan)
                    if st["state"] == "done":
                        s_ = SPEK_SID.get(sid)
                        print(f"lyssna (spek): tystnad {st.get('tystnad_ms')} ms, tolkning {st.get('asr_ms')} ms på "
                              f"{st.get('asr_ljud_s')} s ljud {getattr(EARS, 'tider', {})}, smart turn {st.get('smart_p')}, spek {'räknar' if s_ else 'ingen'}"
                              f"{f' sedan {time.perf_counter() - s_.t0:.2f} s' if s_ else ''}; pass {getattr(sess, 'pass_logg', [])}", flush=True)
                except Exception as e:  # noqa: BLE001 - utan spekulation blir det som förut
                    print("spek:", e, flush=True)
            elif FORE and not q.get("kanal", [""])[0] and self.betrodd():  # appen: hjärnan och rösten i förväg
                try:
                    test_ = q.get("test", ["0"])[0] == "1"
                    who_ = PRESENCE.get("name") if not test_ and time.time() - PRESENCE.get("t", 0) < 30 else None
                    who_ = who_ or q.get("vem", [""])[0] or SENAST_VEM["v"]
                    if q.get("vem", [""])[0] == "publik":  # demon: aldrig de privata minnena, även om kameran känner igen Robin
                        who_ = "publik"
                    test_ = test_ and TORRPROV

                    def ny_text(part, w=who_, t_=test_):
                        with SPEK_LAS:
                            if LISTEN.items.get(sid) is sess and not sess.closed:
                                fore_lyssna(sid, sess, part, SPEK_SID.get(sid), w, getattr(sess, "lang", None) or "sv", t_, 0)
                    sess.ny_text = ny_text
                    spek_lyssna(sid, sess, st, who_, None, test_)
                    if st["state"] == "listening" and q.get("test", ["0"])[0] != "1":
                        vem_fore(sid, sess)
                except Exception as e:  # noqa: BLE001 - utan svar i förväg blir det som förut
                    print("svar i förväg:", type(e).__name__, e, flush=True)
            # Förhämtning: minnets inbäddning av delresultatet medan personen fortfarande pratar (memory.py cachar
            # den), så att hämtningen före svaret är gratis när meningen är klar.
            part = st.get("partial") or ""
            if st["state"] == "listening" and len(part.split()) >= 3 and PREFETCHED.get(sid) != part:
                PREFETCHED[sid] = part
                for k in [k for k in list(PREFETCHED) if k not in LISTEN.items]:  # avbrutna sessioner
                    PREFETCHED.pop(k, None)
                who_now = PRESENCE.get("name") if time.time() - PRESENCE.get("t", 0) < 30 else None
                threading.Thread(target=lambda p=part, w=who_now: twin_for(w or "robin")[0].prefetch(p),
                                 daemon=True).start()
            # Hjärnan läser bakgrunden medan du pratar (brain/robin_brain/forlas.py, TWIN_FORLAS=1): grunden när talet
            # börjar, sedan det nya för varje deltext. Inte medan tvillingen själv svarar, och inte i en paus: frågan är då
            # ofta klar innan inläsningen är det, och svaret fick vänta på den (snitt 0,054 -> 0,062 s vunnet).
            las_in = part if len(part.split()) >= 3 and not (FORE and FORE_GRUND) else ""
            if (forlas.PA and st["state"] == "listening" and sess.speech and getattr(sess, "forlast", None) != las_in
                    and (not las_in or (st.get("tystnad_ms") or 0) < 150)
                    and not q.get("kanal", [""])[0] and self.betrodd()):
                who_now = PRESENCE.get("name") if time.time() - PRESENCE.get("t", 0) < 30 else None
                tw_, las_ = twin_for(who_now or q.get("vem", ["robin"])[0], test=q.get("test", ["0"])[0] == "1")
                if not las_.locked():
                    sess.forlast = las_in
                    tw_.forlasare.deltext(sid, lyssna.refine(las_in), getattr(sess, "sprak", None))
            if st["state"] == "done":  # människoprovet: tystnaden vid turslut, till rt-loggen när svaret kommer
                TURSLUT[spek_nyckel(st.get("text", ""), "", None, None).split("|", 3)[-1]] = {
                    "tystnad_ms": st.get("tystnad_ms"), "smart_p": st.get("smart_p"), "t": time.time()}
                for k_ in [k_ for k_, v_ in TURSLUT.items() if time.time() - v_["t"] > 120]:
                    TURSLUT.pop(k_, None)
            if st["state"] == "done" and q.get("test", ["0"])[0] != "1":  # test: inget sparas för röstträning
                st.update(vem_klar(sid, sess, st["text"]))
                print(f"lyssna: {st['text']!r} ({st.get('speech_s')} s tal, text klar efter "
                      f"{sess.marks.get('first_text', 0):.2f} s)", flush=True)
            if q.get("panel", ["0"])[0] == "1":  # demopanelen: varje utkast, hur länge sedan det började och när det kastades
                nu_ = time.perf_counter()
                st["utkast"] = [[round((nu_ - s_.t0) * 1000), round((nu_ - s_.t_stopp) * 1000) if s_.t_stopp else None, minne_steg(s_.minne), minne_steg(s_.syn)]
                                for s_ in getattr(sess, "utkast", [])]
            if st["state"] in ("done", "noise"):
                LISTEN.drop(sid)
                PREFETCHED.pop(sid, None)
            return self._send(200, json.dumps(st, ensure_ascii=False).encode("utf-8"), "application/json")
        if url.path == "/api/stt":
            t0 = time.perf_counter()
            text = EARS.hear(body)
            # bara_text=1 (WhatsApp-bryggan): bara texten. Röstigenkänningen sparar yttrandet för röstträning om den
            # tror att det är Robin, och en systers röstmeddelande får aldrig hamna där.
            who = {} if parse_qs(url.query).get("bara_text") else identify_speaker(body, text)
            return self._send(200, json.dumps({"text": text, "s": round(time.perf_counter() - t0, 2),
                                               "sprak": getattr(EARS, "senaste_sprak", "sv"), **who},
                                              ensure_ascii=False).encode("utf-8"), "application/json")
        if url.path == "/api/say":  # fast fras (hälsningen), utan att gå via hjärnan
            req = json.loads((body or b"{}").decode("utf-8", "replace"))
            frame = req.get("frame")
            ev, _ = speak_media(req.get("text", ""), None if frame is None else {"c": frame})
            return self._send(200, json.dumps(ev, ensure_ascii=False).encode("utf-8"), "application/json")
        if url.path == "/api/rt":  # realtidsvägen: strömmande hjärna -> röst -> ansikte -> webbläsare
            req = json.loads((body or b"{}").decode("utf-8", "replace"))
            if req.get("bild"):  # kamerabilden just när frågan ställdes (bara i minnet, sparas aldrig)
                import base64
                try:
                    kamera(req.get("kanal")).update(jpg=base64.b64decode(req["bild"]), t=time.time())
                except ValueError:
                    pass
            vem, kan = vem_i_kanal(req.get("vem"), req.get("kanal")), req.get("kanal")
            if not self.betrodd():  # oparad enhet i hemnätet: offentligt läge utan verktyg
                vem, kan = "publik", "okand"
            return self._rt(req.get("text", ""), vem, req.get("frame"), bool(req.get("proaktiv")),
                            test=bool(req.get("test")), screen=req.get("skarm"), lsid=req.get("lsid"), k_nu=req.get("k_nu"),
                            kanal=kan, sprak=req.get("sprak"), halsa=bool(req.get("halsa")), svar=req.get("svar"),
                            panel=bool(req.get("panel")), fast=str(req.get("fast") or "")[:200])
        if url.path == "/api/chat":
            req = json.loads((body or b"{}").decode("utf-8", "replace"))
            return self._chat(req.get("text", ""), (req.get("vem") or parse_qs(url.query).get("vem", ["robin"])[0])
                              if self.betrodd() else "publik",
                              req.get("frame"), bool(req.get("proaktiv")))
        if url.path == "/api/diag":  # mätning från webbläsaren efter varje svar (live.html): uppehåll, hoppade bilder
            try:
                d = json.loads((body or b"{}").decode("utf-8", "replace"))
                d["tid"] = time.strftime("%Y-%m-%d %H:%M:%S")
                d["fran"] = self.client_address[0]
                (REPO / "brain" / "data").mkdir(parents=True, exist_ok=True)
                with open(REPO / "brain" / "data" / "diag.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
                print(f"diag {d['fran']}: uppehåll {d.get('uppehall')} ({d.get('uppehall_ms')} ms), hoppade bilder "
                      f"{d.get('hoppade')}/{d.get('ritade')}, avkodning {d.get('avkodning_ms')} ms/bit, "
                      f"marginal {d.get('minsta_marginal_ms')} ms, buffert {d.get('buffert_s')} -> {d.get('ny_buffert_s')}", flush=True)
            except Exception as e:
                print("diag:", e, flush=True)
            return self._send(200, b"{}", "application/json")
        if url.path.startswith("/api/") and TRAIN:
            return self._train(TRAIN.post, url.path, parse_qs(url.query), body)
        self._send(404, b"", "text/plain")

    def _rt(self, text: str, who: str, frame: int | None, proactive: bool, test: bool = False, screen=None,
            lsid: str | None = None, k_nu: float | None = None, kanal: str | None = None, sprak: str | None = None, halsa: bool = False,
            svar: str | None = None, panel: bool = False, fast: str = ""):
        """fast: en färdig fras (starthälsningen) som sägs som den är, utan hjärnan.
        Realtid. Hjärnan strömmar text; första frasen går till rösten direkt. Rösten strömmar ljudbitar
        (twin/voice/stream_tts.py), varje bit går till ansiktsservern som svarar med bildrutorna för den biten,
        och ljud + bilder skickas till webbläsaren som ndjson-paket ("av"). Röst och ansikte i varsin tråd."""
        import base64
        import http.client
        import queue
        import struct
        import urllib.parse
        nerkopplad = {"v": False}  # avbrutet, eller mottagaren har kopplat ner: sluta räkna röst och ansikte
        twin, lock = twin_for(who, test, kanal)
        # Före allt annat: ett avbrott kan komma så fort webbläsaren har skickat frågan
        post = {"nerkopplad": nerkopplad, "twin": twin, "lock": lock, "spek": None, "klar": threading.Event(),
                "rad_fore": twin.con.execute("SELECT COALESCE(MAX(id), 0) FROM samtal").fetchone()[0]}
        if kanal or svar:
            with RT_AKTIVA_LAS:
                RT_SVAR.pop(kanal or f"svar:{svar}", None)
                RT_SVAR[kanal or f"svar:{svar}"] = post
                while len(RT_SVAR) > 20:
                    RT_SVAR.pop(next(iter(RT_SVAR)))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        lock_out = threading.Lock()
        t0 = time.perf_counter()
        marks = {}
        import last_matning
        last = last_matning.Last()  # grafikkort, processor och andra processer under svaret (analys_lagg.py)
        tidslinje = []  # röstens fraser (start, tid till första ljud, tecken) och fyllnaderna, i tur och ordning
        paket = []  # per av-paket: när ljudet kom från rösten, ansiktets tid, när det skickades och hur länge det tog

        if kanal:
            with RT_AKTIVA_LAS:
                RT_PAGAR.setdefault(kanal, []).append(nerkopplad)

        def emit(obj, rad: str | None = None):  # rad: obj som redan är JSON (ett bildpaket är 1,7 MB, packas en gång)
            if nerkopplad["v"]:
                raise ConnectionResetError("mottagaren har kopplat ner")
            with lock_out:
                try:
                    self.wfile.write(((rad or json.dumps(obj, ensure_ascii=False)) + "\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    nerkopplad["v"] = True
                    raise

        def steg(namn, t=None, **x):  # demopanelen: ett steg just när det händer, i ms från frågan (minus: i förväg)
            if panel:
                try:
                    emit({"type": "steg", "n": namn, "t": round(((t or time.perf_counter()) - t0) * 1000), **x})
                except OSError:
                    pass

        # lsid: webbläsarens levande ström (närvaro/lyssnande i ansiktsservern). Svaret fortsätter då i samma ström,
        # utan att ansiktet fryser medan hjärnan tänker och utan klippbyte före och efter.
        sid = lsid or uuid.uuid4().hex
        state = {"c": int(frame or 0)}
        gestures: list[str] = []
        after: list[str] = []  # gester som ska komma direkt när talet är slut (sten, sax, påse: handen efter "påse!")
        text_q: "queue.Queue[str | None]" = queue.Queue()
        pcm_q: "queue.Queue[tuple[bytes, str | None] | None]" = queue.Queue()
        # True mellan fraser (en hel fras eller reaktion har kommit, nästa har inte börjat): bara där fyller
        # ansiktstråden en lucka med tystnad. Mitt i en fras blev det pauser mitt i orden.
        mellan_fraser = {"v": True}
        llm_done, t_first_piece = threading.Event(), {}  # hjärnan klar / när första frasen kom (se voice_worker)

        def recv_exact(r, n):
            b = b""
            while len(b) < n:
                part = r.read(n - len(b))
                if not part:
                    return None
                b += part
            return b

        style = {"humor": "neutral"}  # humöret från vald skill (brain/robin_brain/skills.py) styr rösten
        # Rösten låses till ett referensklipp per svar: ett nytt humörklipp mitt i svaret ("glad" vid ett utrop) lät som
        # en annan röst, upp och ner i ton (Robin 2026-12-07). Ansiktets leende följer fortfarande frasens känsla.
        rost_las: dict = {}
        mote_st = {"start": True, "hoppar": False, "sagt": False}  # mötets rensning per mening (voice_worker)

        tyst = {"n": 0}  # prov tystnad i rad i röstens ljud, över fraserna (kapa_tystnad)

        rost_conn = [None]

        def voice_worker():  # text -> ljudbitar (strömmande röst)
            vu = urllib.parse.urlparse(TTS_URL)
            while (piece := text_q.get()) is not None:
                if nerkopplad["v"]:  # avbruten: resten av svaret ska aldrig höras, så det räknas inte heller
                    continue
                # Hjärnan skriver klart först (högst RT_HALL_S): när språkmodell, röst och ansikte delade grafikkortet
                # samtidigt (Windows tidsdelar mellan processerna) gick rösten 0,4x och ansiktet 0,5 s/block, dvs
                # långsammare än realtid: 27 avbrott på ett svar om 39 s. Ensam skriver modellen ~110 token/s, så ett
                # långt svar är klart på 2-3 s och sedan hinner röst och ansikte med 2x marginal. Första ljudet blev
                # lika tidigt som förut (då 4,3 s), nu utan avbrott.
                llm_done.wait(max(0.0, t_first_piece.setdefault("t", time.perf_counter()) + RT_HALL_S - time.perf_counter()))
                # Skratt: börjar frasen med "Haha" spelas ett riktigt skratt i Robins röst (ljud/skratt/) med
                # skrattgesten, och resten av frasen läses som vanligt. Förut läste rösten "haha" som ett ord, och
                # ansiktets skrattgest användes aldrig.
                # samma insmickrande inledning efter en mening inne i frasen (korta meningar slås ihop till en fras)
                piece = re.sub(r"(?<=[.!?…]\s)(you'?re|you are) (absolutely |totally |so |completely )?right(\s+that\b|( about (one|that|this) thing)?( though)?\s*[,;:.!—–-]+)\s*(\w)",
                               lambda mm: mm.group(4).upper(), piece, flags=re.I)
                if kanal == "meet":
                    # Mötet rensas per mening, inte per fras: frasen kan börja mitt i en mening (långa meningar delas
                    # vid kommatecken), och när hela frasen hoppades över slutade PIN-svaret på "private," (tagning 14).
                    # Bort: säkerhetsrådet när frågan inte gäller det (captchasvaret slutade med "verify my identity
                    # with a callback"), "But seriously ..." och motfrågor ("What's the agenda?") efter första meningen.
                    sakerhet_ok = bool(MOTE_SAKERHET_FRAGA.search(text))
                    kvar = []
                    for mening in re.split(r"(?<=[.!?…])\s+", piece.strip()):
                        slut = bool(re.search(r"[.!?…][\"'”’)]*$", mening))
                        if mote_st["hoppar"]:
                            mote_st["hoppar"] = not slut
                            continue
                        bort = None
                        if mote_st["start"] and (kvar or mote_st["sagt"]):  # inte kvittot ("Yeah, so, hmm...")
                            if (MOTE_SAKERHET.search(mening) or MOTE_SERIOST.match(mening)) and not sakerhet_ok:
                                bort = "säkerhetsråd/'but seriously'"
                            elif MOTE_INSMICKER.search(mening):  # "Also, you're right that humans are..." (tagning 19)
                                bort = "inställsam mening"
                            # demon (TWIN_DEMO_SCEN): scenen har en fråga tillbaka ("remind you tonight, or ...?")
                            elif (mening.rstrip().endswith("?") or MOTE_FRAGESTART.match(mening)) and not os.environ.get("TWIN_DEMO_SCEN"):
                                bort = "motfråga"
                        if bort:
                            print(f"{bort} i mötet hoppas över: {mening[:60]!r}", flush=True)
                            mote_st["hoppar"] = not slut
                            continue
                        kvar.append(mening)
                        mote_st["start"] = slut
                    if not kvar:
                        continue
                    piece = " ".join(kvar)
                    mote_st["sagt"] = mote_st["sagt"] or not piece.rstrip().endswith(("...", "…"))
                    for fel, ratt in MOTE_TYSKA:
                        piece = fel.sub(ratt, piece)
                if (ms := INSMICKER.match(piece)):
                    piece = piece[ms.end():].strip()
                    piece = re.sub(r"^(and|but|so|och|men)\b[,\s]*", "", piece, flags=re.I)
                    if not re.search(r"\w", piece):
                        continue
                    piece = piece[:1].upper() + piece[1:]
                if (sk := SKRATT_START.match(piece)) and SKRATT:
                    import random as _rnd
                    sk_pcm, sk_repris = _rnd.choice(SKRATT)
                    sk_text = piece[:sk.end()].strip()  # bara skrattet: hela frasen här gav meningen två gånger i texten
                    if sk_repris:  # äkta skratt: ansiktet spelar Robins riktiga rörelse i takt med just det här ljudet
                        # i ansiktets bitar: hela klippet (1,6-2,4 s) i ett anrop gav första bilden efter 0,35-0,5 s. Reprisen börjar med
                        # första biten och ligger sedan kvar i ansiktets ström
                        sk_tyst = 0
                        if FORE:  # tystnaden före skrattet hoppas över, i ljudet och i rörelsen (hela bildrutor)
                            sk_tyst = max(0, (len(sk_pcm) - len(utan_tyst_start(sk_pcm) or sk_pcm)) // 1920)
                            sk_pcm = sk_pcm[sk_tyst * 1920:]
                        pcm_q.put((sk_pcm[:FORSTA_BYTE], sk_text, f"repris:{sk_repris}" + (f"@{sk_tyst}" if sk_tyst else "")))
                        for sk_i in range(FORSTA_BYTE, len(sk_pcm), 19200):
                            pcm_q.put((sk_pcm[sk_i:sk_i + 19200], None))
                    else:
                        gestures.append("skratta")
                        pcm_q.put((sk_pcm, sk_text))
                    marks.setdefault("first_audio", time.perf_counter() - t0)
                    piece = piece[sk.end():].strip()
                    if not re.search(r"\w", piece):
                        continue
                    piece = piece[:1].upper() + piece[1:]
                # Känsla per mening (research/som-en-riktig-manniska C1): ett utrop eller något glatt läses med det
                # glada referensklippet, resten med skillens humör (förut samma ton genom hela svaret).
                kansla = ("glad" if style["humor"] in ("neutral", "vanlig", "lugn") and
                          (AUTO_GLAD.search(piece) or piece.rstrip().endswith("!")) else style["humor"])
                rost_humor[piece] = kansla  # ansiktet ler vid glada fraser
                humor_nu = rost_las.setdefault("h", "neutral" if LAS_ROST_NEUTRAL else kansla)
                upplast = upplast_text(piece, sprak or getattr(twin, "_sprak_nu", None))
                fore = spek.rost_for((humor_nu, upplast), marks.get("rost_fore", 0)) if spek and spek.fore else None
                # en öppen anslutning till rösten för hela svaret (en ny per fras kostade ~16 ms i vart tjugonde anrop)
                t_fras = time.perf_counter()
                if fore:
                    marks["rost_fore"] = marks.get("rost_fore", 0) + 1
                for forsok in (() if fore else (0, 1)):
                    if rost_conn[0] is None:
                        rost_conn[0] = http.client.HTTPConnection(vu.hostname, vu.port, timeout=60)
                    try:
                        rost_conn[0].request("POST", "/say_stream?humor=" + humor_nu,
                                             upplast.encode("utf-8"))
                        r = rost_conn[0].getresponse()
                        break
                    except (http.client.HTTPException, OSError):
                        rost_conn[0].close()
                        rost_conn[0] = None
                        if forsok:
                            raise
                first, hel, n_rost = True, True, 0

                def bitar(r=None if fore else r):
                    while (hdr := recv_exact(r, 4)) is not None:
                        yield recv_exact(r, struct.unpack("<I", hdr)[0])
                for pcm in (fore.bitar() if fore else bitar()):
                    if pcm is None or nerkopplad["v"]:
                        hel = False
                        break
                    n_rost += len(pcm)
                    pcm = kapa_tystnad(pcm, tyst)
                    if not pcm:
                        continue
                    marks.setdefault("first_audio", time.perf_counter() - t0)
                    if first:
                        mellan_fraser["v"] = False
                        marks.setdefault("rost_forsta", time.perf_counter() - t0)
                        tidslinje.append(("röst", round(t_fras - t0, 3), round(time.perf_counter() - t_fras, 3), len(piece)))
                        t_r = fore.t0 if fore else t_fras
                        steg("rost", t_r, forsta=round(((fore.forsta or 0) if fore else time.perf_counter() - t_fras) * 1000), fore=bool(fore))
                    pcm_q.put((pcm, piece if first else None))
                    first = False
                if not hel and fore:
                    fore.avbryt()
                elif not hel:  # avbruten mitt i frasen: resten av ljudet ligger kvar i anslutningen, den kastas
                    rost_conn[0].close()
                    rost_conn[0] = None
                elif not fore and n_rost:  # (ljudet i förväg är redan räknat: dess fart syns inte härifrån)
                    steg("rost_klar", ljud_s=round(n_rost / 48000, 2), s=round(time.perf_counter() - t_fras, 3))
                mellan_fraser["v"] = True
            pcm_q.put(None)

        def face_call(pcm: bytes, final: bool, extra: str | None = None):
            fu = urllib.parse.urlparse(FACE_URL)
            q = {"sid": sid, "state": json.dumps(state), "final": "1" if final else "0", **jpeg, **({"lev": "1"} if lsid else {})}
            if lsid and isinstance(k_nu, (int, float)) and not kk[0]:  # bilden som syns när de här bilderna är framme
                q["visas"] = str(int(k_nu + (time.perf_counter() - t0 + VISAS_MARGINAL_S) * 25) + 1)
            if extra:  # reprisen hör till just det här ljudet (gesterna i kön får vänta ett anrop)
                q["add"] = extra
            elif gestures:
                q["add"] = gestures.pop(0)
            # en öppen anslutning för hela svaret (ett anrop per block om 0,4 s; en ny anslutning kostade ~16 ms i vart
            # tjugonde anrop). Har servern stängt den görs ett nytt försök på en ny.
            for forsok in (0, 1):
                if ansikte_conn[0] is None:
                    ansikte_conn[0] = http.client.HTTPConnection(fu.hostname, fu.port, timeout=60)
                try:
                    t_h = time.perf_counter()
                    ansikte_conn[0].request("POST", "/stream?" + urllib.parse.urlencode(q), pcm)
                    r = ansikte_conn[0].getresponse()
                    data, resume = r.read(), r.getheader("X-Resume")
                    # A4: vad hoppet app <-> ansikte kostar utöver serverns egen tid (anrop, kopiering, avkodning)
                    if r.getheader("X-Srv-Ms"):
                        hopp_ms.append((time.perf_counter() - t_h) * 1000 - float(r.getheader("X-Srv-Ms")))
                    break
                except (http.client.HTTPException, OSError):
                    ansikte_conn[0].close()
                    ansikte_conn[0] = None
                    if forsok:
                        raise
            kk[0] = int(r.getheader("X-K") or 0) if int(r.getheader("X-Frames") or 0) else kk[0]
            k_fran[0] = int(r.getheader("X-K-Fran")) if r.getheader("X-K-Fran") else None
            n = struct.unpack_from("<I", data, 0)[0]
            frames, off = [], 4
            for _ in range(n):
                ln = struct.unpack_from("<I", data, off)[0]
                frames.append(base64.b64encode(data[off + 4:off + 4 + ln]).decode())
                off += 4 + ln
            for f in frames[:int(r.getheader("X-Mellan") or 0)]:  # ansiktets mellanbilder (AF_MELLAN), en per bild
                ln = struct.unpack_from("<I", data, off)[0]
                mellan_av[f] = base64.b64encode(data[off + 4:off + 4 + ln]).decode()
                off += 4 + ln
            return frames, resume

        ansikte_conn = [None]
        mellan_av: dict[str, str] = {}  # bild -> mellanbilden före den (50 bilder/s i webbläsaren; tom = ingen)

        def mellan(frames):
            m = [mellan_av.pop(f, "") for f in frames]
            return {"mellan": m} if any(m) else {}
        rost_humor: dict[str, str] = {}  # fras -> humöret rösten läste den med (känsla per mening)
        hopp_ms: list[float] = []
        k_fran = [None]  # webbläsaren släpper lyssnarbilderna från och med den här: talet fortsätter i bilden som syns
        kk = [0]  # första bildens nummer i ansiktsserverns ström (webbläsaren lägger bilderna i rätt ordning)

        def face_worker():  # ljudbit -> bildrutor -> webbläsaren
            # Varje paket får exakt så mycket ljud som dess bildrutor täcker (960 prov per bild vid 24 kHz/25 fps).
            # Webbläsaren sprider ett pakets bilder över paketets ljud: kom bilderna för en bit först med nästa (Dittos
            # framförhållning) pressades de ihop och huvudet såg ut att snabba upp.
            resume, pend, text_pend = None, b"", None
            BPF = 960 * 2  # byte ljud per bildruta
            fras_nr, senast_gest = 0, -9.0
            sent_audio = [0]
            # Luckor: reaktionen ("Hmm, so...") spelas direkt, men första meningen från rösten kommer ~0,6 s efter att
            # reaktionen tagit slut. Då fick ansiktet inga bilder och frös (Robin 2026-12-06: "hack vid hmm.. okej
            # so.."). Är det som redan skickats på väg att ta slut och inget nytt ljud kommit fylls med 0,4 s tystnad:
            # ansiktet ritar en kort tankepaus i stället för att stå still.
            spelat = {"t0": None, "s": 0.0}
            while True:
                if nerkopplad["v"]:  # avbrutet (/api/avbruten): släpp ansiktets ström direkt
                    break
                # I takt: högst FORE_MAX_S före uppspelningen. Förut ritades hela reaktionen direkt, just när hjärnan
                # läste bilden och rösten startade, och rösten fick sitt första ljud först efter 1,5-2,8 s.
                if spelat["t0"] and spelat["t0"] + spelat["s"] - time.perf_counter() > FORE_MAX_S and not pcm_q.empty():
                    time.sleep(0.02)
                    continue
                kvar = (spelat["t0"] + spelat["s"] - time.perf_counter() - FYLL_MARGINAL_S) if spelat["t0"] else None
                if kvar is not None and not mellan_fraser["v"]:
                    kvar = max(kvar, 0.05)  # mitt i en fras: vänta på rösten, men titta snart igen
                try:
                    item = pcm_q.get(timeout=max(0.005, kvar)) if kvar is not None else pcm_q.get()
                except queue.Empty:
                    if not mellan_fraser["v"]:
                        continue
                    item = (bytes(FYLL_S * 48000 // 10), None)
                    tidslinje.append(("fyll", round(time.perf_counter() - t0, 3)))
                    marks["fyllnad_s"] = round(marks.get("fyllnad_s", 0) + FYLL_S / 10, 1)
                if item is None:
                    break
                pcm, piece, *extra = item
                # Före första bilden: ta allt ljud som redan finns i ett anrop (rösten i förväg ligger klar i små bitar, och ett
                # anrop per bit kostade ~60 ms innan första blocket kunde ritas). Högst ett block.
                while FORE and not paket and len(pcm) < 28800 and not extra:
                    with pcm_q.mutex:
                        nasta = pcm_q.queue[0] if pcm_q.queue else None
                    if not nasta or len(nasta) != 2 or nasta[1]:
                        break
                    pcm += pcm_q.get_nowait()[0]
                if FORE and not extra:
                    if not sent_audio[0]:  # rösten börjar ibland med upp till 0,2 s tystnad: den hörs bara som väntan
                        pcm = utan_tyst_start(pcm)
                        if not pcm:
                            with pcm_q.mutex:
                                if piece and pcm_q.queue and pcm_q.queue[0] and len(pcm_q.queue[0]) == 2:
                                    pcm_q.queue[0] = (pcm_q.queue[0][0], pcm_q.queue[0][1] or piece)
                                    piece = None
                            if piece is None:
                                continue
                            pcm = bytes(960)
                    # Ligger mycket ljud klart ritas det i korta bitar: 2,4 s i ett anrop tog 0,5 s innan något hördes
                    grans = FORSTA_BYTE if not sent_audio[0] else 19200
                    if sent_audio[0] < 120000 and len(pcm) > grans + 9600:
                        with pcm_q.mutex:
                            pcm_q.queue.appendleft((pcm[grans:], None))
                        pcm = pcm[:grans]
                pend += pcm
                # reaktionen och första meningen kan hamna i samma paket: båda ska med i textningen (förut föll
                # meningen bort, "Right, so... which meant ...")
                text_pend = f"{text_pend} {piece}" if text_pend and piece else (text_pend or piece)
                if piece:  # en ny fras börjar höras just nu: en liten gest som passar (hjärnans egna går före)
                    h_fras = rost_humor.get(piece, style["humor"])
                    print(f"fras {fras_nr}: känsla {h_fras} (skill {style['humor']}): {piece[:50]!r}", flush=True)
                    g = auto_gest(piece, h_fras, fras_nr)
                    fras_nr += 1
                    # Rösten läste frasen med det glada klippet (ofta med ett litet skratt i rösten): då ler ansiktet
                    # varje sådan fras, ett riktigt leende och inte bara det lilla, även tätt efter en annan gest. Förut
                    # valdes gesten efter skillens humör och med slump (le_liten i 45 % av fraserna), och rösten
                    # skrattade medan ansiktet var neutralt (Robin 2026-12-07).
                    if h_fras in ("glad", "busig") and not extra and not gestures:
                        gestures.append("le")
                        senast_gest = time.perf_counter()
                    elif g and not gestures and time.perf_counter() - senast_gest > AUTO_GEST_PAUS:
                        gestures.append(g)
                        senast_gest = time.perf_counter()
                if "first_face_call" not in marks:
                    steg("ansikte")
                marks.setdefault("first_face_call", round(time.perf_counter() - t0, 2))
                sent_audio[0] += len(pcm)
                t_in = time.perf_counter() - t0
                frames, resume = face_call(pcm, False, extra[0] if extra else None)
                t_face = time.perf_counter() - t0
                if not frames:
                    continue
                marks.setdefault("first_av", time.perf_counter() - t0)
                marks.setdefault("ljud_fore_bild_s", round(sent_audio[0] / 48000, 2))
                take = min(len(pend), len(frames) * BPF)
                audio, pend = pend[:take], pend[take:]
                pkt = {"type": "av", "audio": base64.b64encode(audio).decode(), "sr": 24000, "frames": frames, **mellan(frames), "k": kk[0],
                       **({"k_fran": k_fran[0]} if k_fran[0] is not None else {}),
                       **({"text": text_pend} if text_pend else {}),
                       **({"marks": {**marks, **({"spek_r1": spek.roster[0].t0 - spek.t0 + (spek.roster[0].forsta or 9),
                                                    "spek_r06": spek.roster[0].t0 - spek.t0 + (spek.roster[0].racker or 9)}
                                                   if spek and spek.fore and spek.roster else {})}} if test and not paket else {})}  # mätningen (hela väntan) läser tiderna
                rad = json.dumps(pkt, ensure_ascii=False)
                t_ut = time.perf_counter() - t0
                try:
                    emit(pkt, rad)
                except OSError:  # avbruten eller nerkopplad: inget mer att skicka (förut en traceback per avbrott)
                    return
                spelat["t0"] = spelat["t0"] or time.perf_counter()
                spelat["s"] += len(audio) / 48000
                steg("block", t0 + t_face, ms=round((t_face - t_in) * 1000), bilder=len(frames),
                     **({"gpu": last.gpu[-1], "vram": last.vram[-1]} if last.vram else {}))
                paket.append({"in": round(t_in, 3), "face_ms": round((t_face - t_in) * 1000), "ut": round(t_ut, 3),
                              "skick_ms": round((time.perf_counter() - t0 - t_ut) * 1000), "ljud_s": round(len(audio) / 48000, 3),
                              "bilder": len(frames), "kB": len(rad) // 1024})
                text_pend = None
            if nerkopplad["v"]:  # avbrutet: strömmen tillbaka till lyssnande, men bara om talet hann börja i den
                if sent_audio[0]:
                    face_call(b"", True)
                return
            gestures[:0] = ["!" + g for g in after]  # direkt efter sista ordet, utan att vänta på en startpunkt
            frames, resume = face_call(b"", True)  # sista bildrutorna och eventuell gest som ska bli klar
            if frames or pend:
                need = len(frames) * BPF
                audio = pend[:need] + b"\0" * max(0, need - len(pend)) if frames else pend  # tystnad under gesten
                emit({"type": "av", "audio": base64.b64encode(audio).decode() if audio else "", "sr": 24000,
                      "frames": frames, **mellan(frames), "k": kk[0], **({"text": text_pend} if text_pend else {})})
            emit({"type": "end", "resume": int(resume or 0), **({"lev": True} if lsid else {})})

        workers = [threading.Thread(target=voice_worker, daemon=True), threading.Thread(target=face_worker, daemon=True)]
        for w in workers:
            w.start()

        # Hjärnan: dela svaret i fraser. Första frasen så tidigt som möjligt (efter 2-3 ord eller ett skiljetecken),
        # sedan hela meningar, så att rösten kommer igång direkt men inte låter hackig.
        twin.camera = dict(kamera(kanal, twin.listener))
        twin.ssp_hander = ssp_hander()
        jpeg = jpeg_for(screen, self.client_address[0])
        # omedelbar reaktion i Robins röst ("Hmm.", "Yeah,") med en gest, medan hjärnan formulerar sig (efter jpeg:
        # ansiktstråden ritar direkt och behöver bildstorleken)
        spek = None if (fast or proactive or halsa or (test and not TORRPROV)) else spek_ta(text, who, kanal, sprak, test)
        if spek:
            with RT_AKTIVA_LAS:
                post["spek"] = spek
                if spek.rad_fore is not None:
                    post["rad_fore"] = spek.rad_fore
            if nerkopplad["v"]:  # avbrutet innan svaret i förväg hann tas
                spek.bryt()
        if not (kanal or test or proactive or halsa or fast):
            SENAST_VEM["v"] = who
        # svaret i förväg har redan sitt eget ljud: ingen reaktion först
        kvitto = None if (fast or proactive or halsa or test or (spek and spek.fore)) else valj_kvitto(text, sprak)
        if kvitto:
            KVITTO_SENASTE[:] = (KVITTO_SENASTE + [kvitto["text"]])[-4:]
            gestures.append(kvitto["gest"])
            # i ansiktets block (första 0,68 s, sedan 0,4 s): hela reaktionen i ett anrop gav första bilden efter 0,5-0,7 s
            kp, forsta_b = kvitto["pcm"], (KVITTO_BLOCK + KVITTO_LA) * 2
            pcm_q.put((kp[:forsta_b], kvitto["text"]))
            for i in range(forsta_b, len(kp), KVITTO_BLOCK * 2):
                pcm_q.put((kp[i:i + KVITTO_BLOCK * 2], None))
            marks["first_audio"] = time.perf_counter() - t0
        fraser, full = Fraser(), []
        sagt_forsta: list = []

        def say(phrase: str):
            # Qwen skriver ibland verktygsanropet som text (<rorelse namn="nicka">). Gör det till en gest, läs det aldrig upp.
            phrase, gs = strip_tags(phrase)
            gestures.extend(g for g in gs if g)
            if re.search(r"\w", phrase):
                phrase = phrase.strip()
                if kvitto and not sagt_forsta:  # första frasen efter reaktionen ("Mhm." -> "Das ist ...")
                    phrase = phrase[:1].upper() + phrase[1:]
                sagt_forsta.append(True)
                marks.setdefault("fras1_ut", time.perf_counter() - t0)
                text_q.put(phrase)

        with RT_AKTIVA_LAS:
            RT_AKTIVA[0] += 1
            if not test:
                VARM["senast"] = time.time()  # ett riktigt svar håller kedjan varm
        def on_tool(n, a, r):
            gestures.append(json.loads(a or "{}").get("namn")) if n == "rorelse" else None
            after.append(json.loads(r or "{}").get("gest")) if n == "sten_sax_pase" else None
            emit({"type": "tavla", "modell": True, **json.loads(a or "{}")}) if n == "tavla" else None
            if n == "be_om_rostprov":
                PRESENCE.update(kategori=json.loads(a or "{}").get("kategori"), kategori_t=time.time())
            emit({"type": "tool", "name": n, "label": TOOL_LABELS.get(n, n), "args": json.loads(a or "{}")})

        def kalla():  # textbitarna: från den spekulativa starten om den räknade på samma text, annars nu
            if fast:
                yield fast
                return
            if spek:
                if spek.roster and spek.roster[0].forsta:
                    marks["spek_rost_s"] = round(spek.roster[0].t0 + spek.roster[0].forsta - t0, 3)  # så långt före fanns ljudet
                marks.update({"spek_" + k: round(v, 3) for k, v in dict(spek.tider).items()})
                marks["spek_fore_s"] = round(spek.t0 - t0, 3)  # negativ: så långt före /api/rt började hjärnan
                steg("hjarna", spek.t0, fore=True)
                visat = False
                for ev in spek.strom():
                    if spek.minne and not visat:
                        visat = True
                        steg("minne", spek.minne["t"], **minne_steg(spek.minne))
                        if spek.syn:
                            steg("syn", spek.syn["t"], **minne_steg(spek.syn))
                    if ev[0] == "tool":
                        on_tool(*ev[1:])
                    else:
                        yield ev[1]
                marks.update({"spek_" + k: round(v, 3) for k, v in spek.tider.items()})
                return
            steg("hjarna")
            twin.memory.rapport = (lambda m: steg("syn" if "bredd" in m else "minne", m["t"], **minne_steg(m))) if panel else None
            twin.avbruten = lambda: nerkopplad["v"]  # (med låset) avbryts svaret släpps hjärnans ström direkt
            try:
                yield from twin.reply(text, sprak=sprak, on_tool=on_tool, proactive=proactive or halsa, halsa=halsa,
                                      redan_sagt=kvitto["text"] if kvitto else None)
            finally:
                twin.avbruten = twin.memory.rapport = None
            marks.update({"hj_" + k: round(v, 3) for k, v in (getattr(twin, "tider", {}) or {}).items()})
        import contextlib
        if fast:  # inget från hjärnans förra svar (skill, tavla, humör) ska följa med
            marks["first_token"], t_ord = 0.0, t0
        try:
            with (contextlib.nullcontext() if spek or fast else lock):
                if nerkopplad["v"]:  # avbrutet medan det väntade på sin tur: frågan ska inte ens börja besvaras
                    raise ConnectionResetError("avbrutet")
                for part in kalla():
                    if "first_token" not in marks and getattr(twin, "tavla_exempel", None):  # begrepp: ett exempel
                        emit({"type": "tavla", **twin.tavla_exempel})
                    elif "first_token" not in marks and getattr(twin, "matte_nu", None):
                        # whiteboarden i appen: talet som ritas (prickar, klossar, tallinje), svaret när barnet räknat rätt
                        mt = re.match(r"(\S+) (\S) (\S+) = (.+)", twin.matte_nu)
                        if mt:
                            emit({"type": "tavla", "a": mt.group(1), "op": mt.group(2), "b": mt.group(3),
                                  "svar": mt.group(4), "ratt": bool(getattr(twin, "matte_ratt", False))})
                    if "first_token" not in marks and not twin.last_skill:  # ingen skill: humöret styr rösten
                        try:
                            from robin_brain import stamning
                            style["humor"] = stamning.humor_for_rost(twin.con)
                        except Exception:
                            pass
                    if "first_token" not in marks and (sk := twin.last_skill):
                        style["humor"] = sk["humor"]
                        emit({"type": "skill", "slug": sk["slug"], "titel": sk["title"], "humor": sk["humor"]})
                    if "first_token" not in marks:
                        t_ord = spek.t0 + spek.tider["forsta"] if spek and "forsta" in spek.tider else time.perf_counter()
                        steg("ord", t_ord)
                    marks.setdefault("first_token", time.perf_counter() - t0)
                    full.append(part)
                    emit({"type": "text", "delta": part})
                    for fras in fraser.feed(part):
                        say(fras)
                rest = fraser.rest()
                if rest:
                    say(rest)
            marks.setdefault("llm_klar", time.perf_counter() - t0)
            if full:
                t_k = spek.t0 + spek.tider["klar"] if spek and "klar" in spek.tider else time.perf_counter()
                steg("hjarna_klar", t_k, ord=len("".join(full).split()), s=round(t_k - t_ord, 3))
            llm_done.set()
            text_q.put(None)
            for w in workers:
                w.join()
            emit({"type": "done", "s": round(time.perf_counter() - t0, 2), "marks": {k: round(v, 2) for k, v in marks.items()},
                  "tidslinje": tidslinje})
            print("rt:", {k: round(v, 2) for k, v in marks.items()}, f"klart {time.perf_counter() - t0:.2f} s", flush=True)
            if hopp_ms:
                hs = sorted(hopp_ms)
                print(f"ansiktshopp: {len(hs)} anrop, median {hs[len(hs) // 2]:.2f} ms, max {hs[-1]:.2f} ms, "
                      f"summa {sum(hs):.0f} ms", flush=True)
            rad = {"typ": "svar", "start": time.time() - (time.perf_counter() - t0), "fran": self.client_address[0],
                   "text": text[:80], "marks": {k: round(v, 3) for k, v in marks.items()},
                   "kvitto": kvitto["text"] if kvitto else None,
                   "turslut": TURSLUT.get(spek_nyckel(text, "", None, None).split("|", 3)[-1]),
                   "klart": round(time.perf_counter() - t0, 3), "jpeg": jpeg, "paket": paket, "tidslinje": tidslinje}
            last.stoppa(lambda r, rad=rad: rt_logg({**rad, "last": r}))
            if not (test or fast):
                hittills_senare(twin, lock)
                observera_senare(twin, lock, kanal)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):  # mobilen kopplade ner (avbröt, laddade om)
            llm_done.set()
            text_q.put(None)
        except Exception as e:
            llm_done.set()
            text_q.put(None)
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            last.klar.set()  # avbrutet svar: mättråden ska inte gå kvar
            if panel:
                for w in workers:
                    w.join(3)
            post["klar"].set()
            with RT_AKTIVA_LAS:
                RT_AKTIVA[0] -= 1
                if kanal and nerkopplad in RT_PAGAR.get(kanal, []):
                    RT_PAGAR[kanal].remove(nerkopplad)

    def _chat(self, text: str, who: str, frame: int | None = None, proactive: bool = False):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        out_lock = threading.Lock()

        def emit(obj):
            with out_lock:
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

        timeline = [None if frame is None else {"c": frame}]  # tidslinjens läge i ansiktsservern
        gestures = []  # gester som modellen bett om och som ännu inte skickats till ansiktsservern

        # Hjärnan skriver klart svaret först (Qwen räknar aldrig samtidigt som röst/video). Sedan körs röst och
        # video parallellt: röst för nästa bit medan videon för förra renderas. Med Qwen 27B (17 GB) blev det
        # för trångt i grafikminnet och parallellt gav 11 s till första klippet; med Qwen 9B finns plats.
        # TWIN_PARALLEL=0 ger strikt en bit i taget.
        import queue
        tts_q, face_q = queue.Queue(), queue.Queue()
        parallel = os.environ.get("TWIN_PARALLEL", "1") == "1"

        def tts_worker():
            while (s := tts_q.get()) is not None:
                face_q.put((s, VOICE.say(s)))
            face_q.put(None)

        def face_worker():
            while (item := face_q.get()) is not None:
                s, wav = item
                ev, timeline[0] = face_media(s, wav, timeline[0], gestures.pop(0) if gestures else None)
                emit(ev)
            while gestures or (timeline[0] and (timeline[0].get("g") or timeline[0].get("p"))):
                ev = finish_gestures(timeline[0], gestures.pop(0) if gestures else None)
                if not ev:
                    break
                emit(ev)
                timeline[0] = {"c": ev["resume"]}

        if parallel:
            workers = [threading.Thread(target=tts_worker, daemon=True), threading.Thread(target=face_worker, daemon=True)]
        else:  # i tur och ordning: röst -> video i samma tråd
            def serial():
                while (s := tts_q.get()) is not None:
                    ev, timeline[0] = face_media(s, VOICE.say(s), timeline[0], gestures.pop(0) if gestures else None)
                    emit(ev)
                face_q.put(None)
                face_worker()  # inga bitar kvar; gör bara klart eventuella gester
            workers = [threading.Thread(target=serial, daemon=True)]
        pending = [""]  # korta meningar slås ihop: Chatterbox hakar upp sig på t.ex. bara "Ellie!"
        sent = [0]

        def speak(sentence, final=False):
            pending[0] = (pending[0] + " " + sentence.strip()).strip()
            # Första biten får vara kort så att tvillingen börjar prata snabbt; resten hinner renderas under tiden.
            need = 7 if sent[0] == 0 else 30
            if sent[0] == 0 and len(pending[0]) > 32:  # första biten: bara de första orden, resten i nästa bit
                cut = pending[0].rfind(" ", 12, 30)
                if cut > 0:
                    tts_q.put(pending[0][:cut].strip())
                    pending[0] = pending[0][cut:].strip()
                    sent[0] += 1
                    need = 30
            if pending[0] and (final or len(pending[0]) >= need) and re.search(r"\w", pending[0]):
                # Långa meningar delas vid kommatecken: kortare bitar ger kortare uppehåll mellan klippen.
                parts = re.split(r"(?<=,)\s+", pending[0]) if len(pending[0]) > 40 else [pending[0]]
                split = []  # delar utan kommatecken: vid "och"/"men", annars vid mellanslaget närmast mitten
                for p in parts:
                    while len(p) > 55:
                        m = [x.start() for x in re.finditer(r"\s(?=(och|men|så|eller)\s)", p) if 15 < x.start() < len(p) - 15]
                        cut = min(m, key=lambda i: abs(i - len(p) // 2)) if m else p.rfind(" ", 0, len(p) // 2 + 10)
                        if cut <= 0:
                            break
                        split.append(p[:cut].strip())
                        p = p[cut:].strip()
                    split.append(p)
                parts = split
                chunk = ""
                for p in parts:
                    chunk = (chunk + " " + p).strip()
                    if len(chunk) >= 25:
                        tts_q.put(chunk)
                        chunk = ""
                if chunk:
                    tts_q.put(chunk)
                pending[0] = ""
                sent[0] += 1

        def tool_event(n, a, r=None):
            args = json.loads(a or "{}")
            if n == "rorelse":
                gestures.append(args.get("namn"))
            if n == "sten_sax_pase":  # visa handen som verktyget slumpade fram
                gestures.append(json.loads(r or "{}").get("gest"))
            if n == "be_om_rostprov":  # Robins nästa yttranden märks med röstläget (för röstträningen)
                PRESENCE["kategori"], PRESENCE["kategori_t"] = args.get("kategori"), time.time()
            emit({"type": "tool", "name": n, "label": TOOL_LABELS.get(n, n), "args": args})

        tools = []
        twin, lock = twin_for(who)
        twin.camera = dict(kamera(None, twin.listener))
        twin.ssp_hander = ssp_hander()
        t0 = time.perf_counter()
        buf = ""
        full = []  # hela svaret, för reserven som gissar röstläget
        try:
            with lock:  # en replik i taget per person (databasen och samtalshistoriken)
                for part in twin.reply(text, on_tool=lambda n, a, r: tools.append((n, a, r)), proactive=proactive):
                    while tools:
                        n, a, r = tools.pop(0)
                        tool_event(n, a, r)
                    emit({"type": "text", "delta": part})
                    full.append(part)
                    buf += part
                    while (m := SENTENCE_END.match(buf)) and len(m.group(1)) > 3:
                        speak(m.group(1))
                        buf = buf[m.end():]
                for n, a, r in tools:
                    tool_event(n, a)
                speak(buf, final=True)
                # Reserv när modellen glömmer be_om_rostprov: gissa röstläget från vad tvillingen bad om.
                if who == "robin" and time.time() - PRESENCE["kategori_t"] > 5:
                    said = "".join(full).lower()
                    for kat, pat in (("las", r"läs(a)? upp|läsa den här|läs den här"), ("lugn_trostande", r"tröst"),
                                     ("skratt", r"skämt|skratta"), ("bestamd", r"tillsägelse|dags att lägga"),
                                     ("berattande", r"berätta (om|lite|något)"), ("glad", r"glad|pepp")):
                        if re.search(pat, said):
                            PRESENCE["kategori"], PRESENCE["kategori_t"] = kat, time.time()
                            break
                tts_q.put(None)
                for w in workers:
                    w.start()
                for w in workers:
                    w.join()
            emit({"type": "done", "s": round(time.perf_counter() - t0, 2)})
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):  # mobilen kopplade ner (avbröt, laddade om)
            pass
        except Exception as e:  # visa felet i appen i stället för att tystna
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})


TRAIN = None  # träningsrummet (traning_api.py), skapas i main


class DualServer(ThreadingHTTPServer):
    """http och https på samma port: en TLS-anslutning börjar alltid med byten 0x16. Mobilen behöver https för
    kameran (inspelningsläget); laptopen och allt annat fortsätter med vanlig http. Ingen ny port i brandväggen."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        try:
            import inspelning
            self.tls = inspelning.ssl_context()
        except Exception as e:
            print("https av (inget certifikat):", e, flush=True)
            self.tls = None

    def finish_request(self, request, client_address):  # körs i anslutningens egen tråd
        if self.tls:
            import socket
            try:
                request.settimeout(10)
                first = request.recv(1, socket.MSG_PEEK)
                request.settimeout(None)
                if first == b"\x16":
                    request = self.tls.wrap_socket(request, server_side=True)
            except (OSError, ValueError):  # t.ex. mobilen som avbryter första gången den ser certifikatet
                try:
                    request.close()
                except OSError:
                    pass
                return
        super().finish_request(request, client_address)


HALSA_TJANSTER = [("Hjärnan (llama-server)", "http://127.0.0.1:1234/health"),
                  ("Reranker (minnet)", "http://127.0.0.1:8799/"),
                  ("Igenkänning (ansikte/röst)", VOICE_URL + "/"),
                  ("Rösten (TTS)", TTS_URL + "/"),
                  ("Ansiktet (Avatar Forcing)", FACE_URL + "/"),
                  ("Home Assistant", "http://127.0.0.1:8123/")]


def halsa() -> dict:
    """Svarar tjänsterna? En kort GET per tjänst (parallellt, 1,5 s timeout); alla HTTP-svar räknas som uppe."""
    import urllib.error

    def kolla(namn, url):
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                body = r.read(200000)
            ok, extra = True, ""
            if "1234" in url:
                # llama-server (brain/hjarnan.ps1) svarar {"status": "ok"} på /health när modellen är laddad. Den gamla
                # LM Studio-kontrollen (robin-hjarna + robin-minne i modellistan) gav alltid rött: inbäddningen ligger
                # numera i rerankertjänsten (8799).
                try:
                    status = json.loads(body).get("status")
                    ok, extra = status == "ok", f"status: {status}"
                except (ValueError, AttributeError):
                    pass
        except urllib.error.HTTPError:
            ok, extra = True, ""
        except Exception as e:  # noqa: BLE001
            ok, extra = False, type(e).__name__
        return {"namn": namn, "url": url.split("/api/")[0].rstrip("/"), "uppe": ok,
                "ms": round((time.perf_counter() - t) * 1000), "info": extra}
    res = [None] * len(HALSA_TJANSTER)
    tr = [threading.Thread(target=lambda i=i, n=n, u=u: res.__setitem__(i, kolla(n, u)), daemon=True)
          for i, (n, u) in enumerate(HALSA_TJANSTER)]
    [t.start() for t in tr]
    [t.join(3) for t in tr]
    minne = {}
    try:
        twin, lock = twin_for("robin")
        if lock.acquire(timeout=1):
            try:
                c = twin.con
                minne = {"minnen": c.execute("SELECT COUNT(*) FROM minnen WHERE giltig_till IS NULL").fetchone()[0],
                         "livslogg_veckor": c.execute("SELECT COUNT(*) FROM livslogg").fetchone()[0],
                         "personer": c.execute("SELECT COUNT(*) FROM entiteter WHERE typ = 'person'").fetchone()[0]}
            finally:
                lock.release()
    except Exception as e:  # noqa: BLE001
        minne = {"fel": str(e)}
    return {"tid": time.strftime("%Y-%m-%d %H:%M:%S"), "tjanster": [r for r in res if r], "minne": minne,
            "stt_laddad": EARS.model is not None or (STROM and EARS.strom_finns())}


def halsa_html(h: dict) -> str:
    import html as _h
    rader = "".join(
        f"<tr><td>{'🟢' if r['uppe'] else '🔴'}</td><td>{_h.escape(r['namn'])}</td><td>{_h.escape(r['url'])}</td>"
        f"<td>{r['ms']} ms</td><td>{_h.escape(r['info'])}</td></tr>" for r in h["tjanster"])
    m = h.get("minne", {})
    alla = all(r["uppe"] for r in h["tjanster"])
    return f"""<!doctype html><html lang="sv"><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Tvillingen – läget</title>
<style>body{{font:15px system-ui,sans-serif;margin:2rem;max-width:56rem;color:#222}}h1{{font-size:1.4rem}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:.45rem .6rem;border-bottom:1px solid #ddd;text-align:left}}
.sum{{font-size:1.1rem;margin:1rem 0}}small{{color:#777}}</style></head><body>
<h1>Tvillingen – läget</h1>
<div class="sum">{'Allt är uppe.' if alla else 'Något är nere: kör <code>start_tvillingen.ps1</code>.'}</div>
<table><tr><th></th><th>Tjänst</th><th>Adress</th><th>Svar</th><th>Info</th></tr>{rader}
<tr><td>{'🟢' if h['stt_laddad'] else '🟡'}</td><td>Taligenkänning (Whisper i appen)</td><td></td><td></td>
<td>{'laddad' if h['stt_laddad'] else 'laddas'}</td></tr></table>
<p>Minnet: {m.get('minnen', '?')} minnen, {m.get('livslogg_veckor', '?')} veckor livslogg, {m.get('personer', '?')} personer.</p>
<small>Uppdaterad {h['tid']} (laddas om var tionde sekund).</small></body></html>"""


VAKEN_S = float(os.environ.get("TWIN_VAKEN_S", "120"))  # väckningen: så länge utan svar innan hjärnan pingas (0 = av)


def _forvarm_loop():
    """Håller LM Studios prefix-cache varm: systemprompten för Robin förbearbetas vid start, och var tionde minut för
    de tvillingar vars prompt har ändrats (profilen skrivs om på natten, nya minnen i kärnan). Första svaret på morgonen
    väntade annars ~2 s. Hoppar över en tvilling som just svarar (låset)."""
    import time as _t
    twin_for("robin")
    senast_koll = 0.0
    while True:
        # Väckningen (2026-12-07): första svaret efter en kvarts vila tog 6 s, hjärnan 5,8 s före första ordet (Windows
        # flyttar ut den lågprioriterade hjärnans minne när andra jobb tar grafikkortet). Stått oanvänd i VAKEN_S:
        # samma prefix som ett riktigt svar, ett token (~60 ms), så att minnet och promptcachen ligger varma.
        vaken = VAKEN_S > 0 and _t.time() - max(VARM["senast"], senast_koll) > VAKEN_S and VARM["redo"] and not VARM["pagar"]
        andrad = _t.time() - senast_koll >= 600
        if vaken or andrad:
            with TWINS_LOCK:
                par = list(TWINS.items())
            # väckningen bara för den senast använda tvillingen (Meet: publik:meet): två platser i hjärnan, och fler
            # prefix i rad skulle tränga ut varandras cache
            sist = max((k for k, _ in par if ":test" not in k), key=lambda k: getattr(TWINS[k][0], "_senast_t", 0), default="robin")
            for key, (twin, lock) in par:
                if lock.acquire(blocking=False):
                    try:
                        t0 = _t.perf_counter()
                        if twin.forvarm(tvinga=vaken and key == sist):
                            ms = (_t.perf_counter() - t0) * 1000
                            if not vaken or ms > 300:  # en väckning över 0,3 s: hjärnan hade hunnit bli kall
                                print(f"förvärmd: {key} ({ms:.0f} ms{', väckning' if vaken else ''})", flush=True)
                    finally:
                        lock.release()
            senast_koll = _t.time()
        _t.sleep(30)


def main():
    global TRAIN
    sys.stdout.reconfigure(encoding="utf-8")
    # Whisper (turslutet) delar grafikkortet med ansiktets lyssnarbilder i en annan process, och Windows turas om mellan
    # processerna: KB-Whisper large tar 234 ms ensam men 330-640 ms live (svenska svar 1,0-2,2 s efter frågan). Med
    # appen på "high" (ansiktet normal, hjärnan idle): 257-452 ms, svaren 0,71-1,04 s, ansiktet 0 sena bilder (2026-12-07).
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
        import gpu_prio
        klass = os.environ.get("TWIN_GPU_KLASS", "high")
        print(f"appens grafikkortsprioritet {klass}: status {gpu_prio.satt(os.getpid(), klass):#x}", flush=True)
    except Exception as e:  # noqa: BLE001 - utan prioriteten fungerar allt, bara långsammare turslut
        print("grafikkortsprioritet:", e, flush=True)
    threading.Thread(target=EARS.warm, daemon=True).start()  # ladda Whisper medan sidan öppnas
    try:
        ladda_kvitton()
        ladda_skratt()
    except Exception as e:  # noqa: BLE001 - utan reaktioner svarar tvillingen som förut
        print("reaktioner:", e, flush=True)
    threading.Thread(target=_forvarm_loop, daemon=True, name="forvarm").start()
    import traning_api
    TRAIN = traning_api.TrainingAPI(EARS, VOICE_URL, identity_call, lambda: Twin("robin", save=False))
    # TWIN_HOST=0.0.0.0 gör appen nåbar från hemnätverket (laptopen, twin/laptop/tvilling.py). Kräver att
    # port 8790 är öppen för lokala subnätet i Windows brandvägg.
    srv = DualServer((os.environ.get("TWIN_HOST", "127.0.0.1"), PORT), Handler)
    print(f"Tvillingen: http://127.0.0.1:{PORT}   (?vem=elsa för ett av barnen)", flush=True)
    if srv.tls and os.environ.get("TWIN_HOST") == "0.0.0.0":
        import inspelning
        for ip in inspelning.lan_ips():
            print(f"Inspelningsläget i mobilen: https://{ip}:{PORT}/inspelning", flush=True)
    varm_upp()  # körs mot den egna servern, som lyssnar från raden ovan
    srv.serve_forever()


if __name__ == "__main__":
    main()
