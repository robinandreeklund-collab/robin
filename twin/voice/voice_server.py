"""Röstserver: text -> Robins klonade röst (Chatterbox Multilingual, svenska). Körs i twin/voice/.venv.

  .venv\\Scripts\\python.exe voice_server.py        (port 8792)

  POST /say  (text, UTF-8)  -> wav (24 kHz mono)

Referensklippet är Robins egen röst inspelad via laptopen i 48 kHz (ljud/referens_laptop.wav, gitignorerat);
finns den inte används Pocket-klippet ljud/referens_18s.wav.
Webbservern (twin/app/server.py) använder den här om den kör, annars Piper.
"""
import argparse
import os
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
# Röstklon: 15 s fritt prat ur videoinspelningen (mobilens inspelningsläge). Mätt 2026-11-30 med en oberoende
# talarverifierare (twin/eval/rostlikhet.py): likare Robin än laptopklippet på både video- och Pocket-facit
# (0,96/0,94 mot 0,93/0,93), med fullt frekvensomfång. Pocket-klippen mätte lika högt men klonen blev dov
# (telefonljud, inget över 6 kHz). Humören har egna videoklipp i ljud/humor/. TWIN_VOICE_REF skriver över.
REF = os.environ.get("TWIN_VOICE_REF") or str(
    next((p for p in (HERE / "ljud" / "referens_video.wav", HERE / "ljud" / "referens_laptop.wav",
                      HERE / "ljud" / "referens_18s.wav") if p.exists()),
         HERE / "ljud" / "referens_18s.wav"))
JOBS: "queue.Queue" = queue.Queue()
STREAMER = None                 # StreamTTS, skapas vid start
STREAM_LOCK = threading.Lock()
# Humör (brain/robin_brain/skills.py): hur uttrycksfull rösten är, och ett eget referensklipp per humör när Robin har
# spelat in ett i träningsrummet (ljud/humor/<humör>.wav, gitignorerat). Inställningarna räknas fram en gång per humör.
HUMOR = {"neutral": 0.5, "glad": 0.7, "lugn": 0.35, "bestamd": 0.6, "busig": 0.75, "berattande": 0.45}
HUMOR_DIR = HERE / "ljud" / "humor"
CONDS: dict = {}


def conds_for(humor: str):
    humor = humor if humor in HUMOR else "neutral"
    if humor not in CONDS:
        ref = HUMOR_DIR / f"{humor}.wav"
        TTS.prepare_conditionals(str(ref) if ref.exists() else REF, exaggeration=HUMOR[humor])
        CONDS[humor] = TTS.conds
        print(f"röst: humör {humor} ({ref.name if ref.exists() else 'standardklipp'}, uttryck {HUMOR[humor]})", flush=True)
    return CONDS[humor]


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


# ---------------- igenkänning: vem pratar? ----------------
# Ansikte: FaceNet (facenet-pytorch, VGGFace2). Röst: Chatterbox egna röstavtryck (VoiceEncoder).
# Ansikten: familjen i twin/private/personer/<namn>/ (Robin lade in dem 2026-11-30). Röst: bara Robin.
# Bilder och avtryck stannar lokalt; barnens röster sparas aldrig.
FACE_THRESHOLD = 0.60   # cosinuslikhet, FaceNet
VOICE_THRESHOLD = 0.82  # cosinuslikhet, VoiceEncoder (en annan man låg kring 0,80 i testet; justeras)
ID = {"face": [], "voice": []}  # face: [(namn, avtryck)], voice: [avtryck] (Robin)
# Igenkänningens enhet. --bara-igenkanning kör på processorn (TWIN_IGENKANNING_ENHET=cuda för kortet): modellerna är
# små, och en egen CUDA-kontext med PyTorchs cache tog 2 GB grafikminne som hjärnan behöver (2026-12-09).
ENHET = "cuda"


def _face_models():
    from facenet_pytorch import MTCNN, InceptionResnetV1
    if "mtcnn" not in ID:
        ID["mtcnn"] = MTCNN(image_size=160, margin=20, device=ENHET, post_process=True)
        ID["facenet"] = InceptionResnetV1(pretrained="vggface2").eval().to(ENHET)
    return ID["mtcnn"], ID["facenet"]


def _face_embedding(img_bytes: bytes):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")
    mtcnn, net = _face_models()
    face = mtcnn(img)
    if face is None:
        return None
    with torch.no_grad():
        e = net(face.unsqueeze(0).to(ENHET))[0].cpu().numpy()
    return e / np.linalg.norm(e)


def _voice_embedding(wav_bytes: bytes):
    import librosa
    import numpy as np
    w, _ = librosa.load(io.BytesIO(wav_bytes), sr=16000)
    if len(w) < 16000 * 0.8:  # för kort för ett pålitligt röstavtryck
        return None
    e = TTS.ve.embeds_from_wavs([w], sample_rate=16000)[0]
    return e / np.linalg.norm(e)


def _best(kind, e):
    import numpy as np
    return max((float(np.dot(e, x)) for x in ID[kind]), default=0.0)


def _best_face(e):
    """(namn, likhet) för den person ansiktet liknar mest."""
    import numpy as np
    best = (None, 0.0)
    for name, x in ID["face"]:
        s = float(np.dot(e, x))
        if s > best[1]:
            best = (name, s)
    return best


def enroll_from_disk():
    """Robins ansikte från selfien, rösten från referensklippet och sparade samtalsklipp."""
    for img in sorted((HERE.parent / "private" / "personer").glob("*/*.jpg")):
        if (e := _face_embedding(img.read_bytes())) is not None:
            ID["face"].append((img.parent.name, e))
    clips = [HERE / "ljud" / "referens_18s.wav"] + sorted((HERE / "samtal").glob("*/*.wav"))[-50:]
    for c in clips:
        if c.exists() and (e := _voice_embedding(c.read_bytes())) is not None:
            ID["voice"].append(e)
    names = sorted({n for n, _ in ID["face"]})
    print(f"igenkänning: {len(ID['face'])} ansikten ({', '.join(names)}), {len(ID['voice'])} röstprov för Robin", flush=True)


def gpu(fn):
    done, box = threading.Event(), {}
    JOBS.put((fn, done, box))
    done.wait()
    if "e" in box:
        raise box["e"]
    return box["r"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        import json
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        from urllib.parse import parse_qs, urlparse
        url = urlparse(self.path)
        if url.path == "/reload_humor":  # nya referensklipp per humör från träningsrummet
            with STREAM_LOCK:
                CONDS.clear()
            return self._json({"ok": True})
        if url.path == "/say_stream":  # strömmande röst: [4 byte längd] + PCM16LE 24 kHz, bit för bit
            humor = parse_qs(url.query).get("humor", ["neutral"])[0]
            import struct
            import numpy as np
            text = body.decode("utf-8").strip()
            if text.endswith((",", ";")):
                text = text[:-1] + "."
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            st = {}
            with STREAM_LOCK:  # en röst i taget
                TTS.conds = conds_for(humor)
                for chunk in STREAMER.stream(text, stats=st):
                    pcm = (np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()
                    try:
                        self.wfile.write(struct.pack("<I", len(pcm)) + pcm)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
            import torch
            torch.cuda.empty_cache()  # ge tillbaka reserverat minne (hjärnan, ansiktet och Whisper delar kortet)
            print(f"röst (ström, {humor}): första {st.get('first', 0):.2f} s, {st.get('audio', 0):.1f} s ljud på "
                  f"{st.get('total', 0):.2f} s: {text[:50]}", flush=True)
            return
        if self.path == "/identify_face":  # jpeg -> {"face": bool, "robin": likhet, "is_robin": bool}
            e = gpu(lambda: _face_embedding(body))
            name, s = _best_face(e) if e is not None else (None, 0.0)
            known = name if s >= FACE_THRESHOLD else None
            return self._json({"face": e is not None, "name": known, "score": round(s, 3),
                               "robin": round(s, 3) if name == "robin" else 0.0, "is_robin": known == "robin"})
        if self.path == "/identify_voice":  # wav -> {"robin": likhet, "is_robin": bool}
            e = gpu(lambda: _voice_embedding(body))
            s = _best("voice", e) if e is not None else 0.0
            return self._json({"voice": e is not None, "robin": round(s, 3), "is_robin": s >= VOICE_THRESHOLD})
        if self.path == "/enroll_voice":  # wav från ett samtal där ansiktet visar att det är Robin
            e = gpu(lambda: _voice_embedding(body))
            if e is not None:
                ID["voice"].append(e)
            return self._json({"ok": e is not None, "prov": len(ID["voice"])})
        text = body.decode("utf-8")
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
    ap.add_argument("--bara-igenkanning", action="store_true",
                    help="bara ansikte och röst (talet sköts av voice_server_vox.py): laddar inte Chatterbox talmodell")
    args = ap.parse_args()
    if args.bara_igenkanning:
        global ENHET
        ENHET = os.environ.get("TWIN_IGENKANNING_ENHET", "cpu")
        # Bara röstavtrycksmodellen (ve.pt, liten) ur Chatterbox; talmodellen (ca 5,9 GB grafikminne) behövs inte.
        import types
        from huggingface_hub import hf_hub_download
        from chatterbox.models.voice_encoder import VoiceEncoder
        import torch
        ve = VoiceEncoder()
        ve.load_state_dict(torch.load(hf_hub_download("ResembleAI/chatterbox", "ve.pt"), map_location="cpu",
                                      weights_only=True))
        TTS = types.SimpleNamespace(ve=ve.to(ENHET).eval())
        print(f"igenkänningen kör på {ENHET}", flush=True)
        threading.Thread(target=worker, daemon=True).start()
        gpu(enroll_from_disk)
        print(f"Igenkänning (ansikte + röst): http://127.0.0.1:{args.port}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
        return
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    TTS = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    threading.Thread(target=worker, daemon=True).start()
    for _ in range(2):  # uppvärmning
        say("Hej, nu är jag igång.")
    global STREAMER
    from stream_tts import StreamTTS
    STREAMER = StreamTTS(TTS, REF, cfm_steps=5)  # strömmande röst: 5 steg (7 gav RTF 0,85 och hack när ansiktet räknar samtidigt)
    for _ in STREAMER.stream("Hej, nu är jag igång."):
        pass
    # Alla humörs röstinställningar direkt: första svaret i ett nytt humör låg annars flera sekunder efter.
    gpu(lambda: [conds_for(h) for h in HUMOR])
    gpu(enroll_from_disk)
    print(f"Röstserver: http://127.0.0.1:{args.port} (referens {Path(REF).name})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
