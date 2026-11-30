"""Röstserver: text -> Robins klonade röst (Chatterbox Multilingual, svenska). Körs i twin/voice/.venv.

  .venv\\Scripts\\python.exe voice_server.py        (port 8792)

  POST /say  (text, UTF-8)  -> wav (24 kHz mono)

Referensklippet är 18 s av Robins egen röst från en Pocket-inspelning (ljud/referens_18s.wav, gitignorerat).
Webbservern (twin/app/server.py) använder den här om den kör, annars Piper.
"""
import argparse
import io
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
TTS = None
REF = str(HERE / "ljud" / "referens_18s.wav")
JOBS: "queue.Queue" = queue.Queue()


def worker():
    """All GPU-generering i en tråd (samma skäl som i ansiktsservern)."""
    while True:
        fn, done, box = JOBS.get()
        try:
            box["r"] = fn()
        except Exception as e:
            box["e"] = e
        done.set()
        import torch
        torch.cuda.empty_cache()  # dela grafikminnet med Qwen och ansiktet (se face_server.py)


def say(text: str) -> bytes:
    # En bit som slutar med kommatecken fick Chatterbox att fortsätta babbla (19 s ljud för en halv mening).
    text = text.strip()
    if text.endswith((",", ";")):
        text = text[:-1] + "."

    def gen():
        t = time.perf_counter()
        wav = TTS.generate(text, language_id="sv", audio_prompt_path=REF, exaggeration=0.5, cfg_weight=0.5)
        # Säkerhet: aldrig mycket längre än texten rimligen tar att säga (ca 14 tecken/s, plus marginal).
        max_len = int((len(text) / 11 + 1.5) * TTS.sr)
        if wav.shape[-1] > max_len:
            print(f"röst: klippte {wav.shape[-1] / TTS.sr:.1f} s till {max_len / TTS.sr:.1f} s", flush=True)
            wav = wav[..., :max_len]
        buf = io.BytesIO()
        sf.write(buf, wav.squeeze(0).cpu().numpy(), TTS.sr, format="WAV", subtype="PCM_16")
        print(f"röst: {wav.shape[-1] / TTS.sr:.1f} s på {time.perf_counter() - t:.2f} s: {text[:50]}", flush=True)
        return buf.getvalue()
    done, box = threading.Event(), {}
    JOBS.put((gen, done, box))
    done.wait()
    if "e" in box:
        raise box["e"]
    return box["r"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        data = say(text)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    global TTS
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8792)
    args = ap.parse_args()
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    TTS = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    threading.Thread(target=worker, daemon=True).start()
    for _ in range(2):  # uppvärmning
        say("Hej, nu är jag igång.")
    print(f"Röstserver: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
