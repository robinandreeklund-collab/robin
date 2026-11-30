"""Tvillingen i webbläsaren: ansikte (twin/index.html) + hjärna (brain/) + röst + tal till text, helt lokalt.

  brain\\.venv\\Scripts\\python.exe twin\\app\\server.py          ->  http://127.0.0.1:8790
  ?vem=elsa i adressen pratar som ett av barnen.

Kräver att twin/private/ har model.json + photo.jpg (+ teeth.png), byggda med twin/build_model.py.

- Tal till text: KB-Whisper large (KBLab, svensk) via faster-whisper på GPU:n.
- Text till tal: Piper (sv_SE-nst, lokal neural röst) tills Robins egen röst finns.
- Svaret strömmas: varje mening blir ljud så fort den är klar, så tvillingen börjar prata direkt.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
REPO = TWIN.parent
PRIVATE = TWIN / "private"
sys.path.insert(0, str(REPO / "brain"))

from robin_brain import Twin  # noqa: E402

PORT = int(os.environ.get("TWIN_PORT", "8790"))
SENTENCE_END = re.compile(r"(.+?[.!?…:])(\s+|$)", re.S)


# ---------------- text till tal (Piper, lokal neural svensk röst) ----------------
class Voice:
    """Piper (rhasspy) med rösten sv_SE-nst (man). Körs på CPU, under 0,1 s per mening.
    Byts mot Robins egen klonade röst när den finns (research §4)."""

    def __init__(self, name: str = os.environ.get("TWIN_VOICE", "nst")):
        from huggingface_hub import hf_hub_download
        from piper import PiperVoice
        base = f"sv/sv_SE/{name}/medium/sv_SE-{name}-medium.onnx"
        hf_hub_download("rhasspy/piper-voices", base + ".json")
        self.voice = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", base))
        self.lock = threading.Lock()

    def say(self, text: str) -> bytes:
        import io
        import wave
        buf = io.BytesIO()
        with self.lock, wave.open(buf, "wb") as w:
            self.voice.synthesize_wav(text, w)
        return buf.getvalue()

# ---------------- tal till text (KB-Whisper) ----------------
class Ears:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()

    def _load(self):
        # cuBLAS/cuDNN från pip-paketen nvidia-* måste hittas av CTranslate2 på Windows.
        import site
        for sp in site.getsitepackages():
            for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
                p = Path(sp) / sub
                if p.exists():
                    os.add_dll_directory(str(p))
                    os.environ["PATH"] = str(p) + os.pathsep + os.environ["PATH"]
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download
        path = snapshot_download("KBLab/kb-whisper-large", allow_patterns=[
            "model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"])
        self.model = WhisperModel(path, device="cuda", compute_type="float16")

    def warm(self):
        with self.lock:
            if self.model is None:
                self._load()

    def hear(self, audio: bytes) -> str:
        self.warm()
        # Avkoda med ffmpeg (webm/opus från webbläsaren, wav, m4a ...) till 16 kHz mono float32.
        # faster-whispers egen avkodning kräver en PyAV-version som saknar färdiga hjul för Windows.
        import numpy as np
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le",
                              "-ac", "1", "-ar", "16000", "pipe:1"], input=audio, capture_output=True, check=True).stdout
        samples = np.frombuffer(pcm, dtype=np.float32)
        with self.lock:
            segs, _ = self.model.transcribe(samples, language="sv", beam_size=5, vad_filter=True)
            return " ".join(s.text.strip() for s in segs).strip()


VOICE, EARS = Voice(), Ears()
AUDIO: dict[str, bytes] = {}  # meningar som väntar på att hämtas
TWINS: dict[str, tuple[Twin, threading.Lock]] = {}
TWINS_LOCK = threading.Lock()


def twin_for(who: str) -> tuple[Twin, threading.Lock]:
    who = (who or "robin").lower()
    with TWINS_LOCK:
        if who not in TWINS:
            TWINS[who] = (Twin(who), threading.Lock())
        return TWINS[who]


TOOL_LABELS = {
    "lagg_till_inkop": "🛒 La till på inköpslistan", "visa_inkopslista": "🛒 Tittade på inköpslistan",
    "bocka_av_inkop": "✅ Bockade av", "skapa_paminnelse": "⏰ Skapade en påminnelse",
    "visa_paminnelser": "⏰ Tittade på påminnelserna", "kom_ihag": "🧠 Kommer ihåg", "glom_minne": "🗑️ Glömde ett minne",
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        p = url.path
        if p in ("/", "/index.html"):
            if not (PRIVATE / "model.json").exists():
                return self._send(200, (HERE / "saknar_foto.html").read_bytes(), "text/html; charset=utf-8")
            html = (TWIN / "index.html").read_text(encoding="utf-8")
            overlay = (HERE / "app.html").read_text(encoding="utf-8")
            html = html.replace("</body>", overlay + "\n</body>")
            return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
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
        if p.startswith("/tts/"):
            data = AUDIO.pop(p[5:], None)
            return self._send(200, data, "audio/wav") if data else self._send(404, b"", "text/plain")
        if p == "/api/status":
            return self._send(200, json.dumps({"stt": EARS.model is not None}).encode(), "application/json")
        self._send(404, b"", "text/plain")

    def do_POST(self):
        url = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        if url.path == "/api/stt":
            t0 = time.perf_counter()
            text = EARS.hear(body)
            return self._send(200, json.dumps({"text": text, "s": round(time.perf_counter() - t0, 2)},
                                              ensure_ascii=False).encode("utf-8"), "application/json")
        if url.path == "/api/say":  # fast fras (hälsningen), utan att gå via hjärnan
            text = json.loads(body or b"{}").get("text", "")
            key = uuid.uuid4().hex
            AUDIO[key] = VOICE.say(text)
            return self._send(200, json.dumps({"url": f"/tts/{key}", "text": text}, ensure_ascii=False).encode("utf-8"),
                              "application/json")
        if url.path == "/api/chat":
            req = json.loads(body or b"{}")
            return self._chat(req.get("text", ""), req.get("vem") or parse_qs(url.query).get("vem", ["robin"])[0])
        self._send(404, b"", "text/plain")

    def _chat(self, text: str, who: str):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        def speak(sentence):
            sentence = sentence.strip()
            if not re.search(r"\w", sentence):
                return
            key = uuid.uuid4().hex
            AUDIO[key] = VOICE.say(sentence)
            emit({"type": "audio", "url": f"/tts/{key}", "text": sentence})

        tools = []
        twin, lock = twin_for(who)
        t0 = time.perf_counter()
        buf = ""
        try:
            with lock:  # en replik i taget per person (databasen och samtalshistoriken)
                for part in twin.reply(text, on_tool=lambda n, a, r: tools.append((n, a, r))):
                    while tools:
                        n, a, r = tools.pop(0)
                        emit({"type": "tool", "name": n, "label": TOOL_LABELS.get(n, n), "args": json.loads(a or "{}")})
                    emit({"type": "text", "delta": part})
                    buf += part
                    while (m := SENTENCE_END.match(buf)) and len(m.group(1)) > 3:
                        speak(m.group(1))
                        buf = buf[m.end():]
                for n, a, r in tools:
                    emit({"type": "tool", "name": n, "label": TOOL_LABELS.get(n, n), "args": json.loads(a or "{}")})
                speak(buf)
            emit({"type": "done", "s": round(time.perf_counter() - t0, 2)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # visa felet i appen i stället för att tystna
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    threading.Thread(target=EARS.warm, daemon=True).start()  # ladda Whisper medan sidan öppnas
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Tvillingen: http://127.0.0.1:{PORT}   (?vem=elsa för ett av barnen)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
