"""Ansiktsserver: MuseTalk i minnet, ljud in -> videoklipp av Robin ut, med styrbara gester. Körs i twin/demo/.venv.

  .venv\\Scripts\\python.exe face_server.py      (rörelsebanken från motion_bank.py, port 8791)

Rörelsebanken är en video: tomgång (som loopar sömlöst) följd av gester (titta höger, nicka ...). Allt börjar och
slutar i fotots egen pose, och tomgången har neutrala punkter ungefär varannan sekund där en gest kan hakas in.
Första gången förbereds banken för MuseTalk (ansiktsrutor, masker, latenter, några minuter).

  GET  /info                         {"frames", "fps", "idle", "gestures"}
  GET  /idle.mp4                     tomgångsloopen, utan ljud
  POST /render?state=S&add=G  (wav)  -> mp4 där munnen följer ljudet. S är tidslinjens läge (JSON, eller bara
                                       en bildruta i tomgången), G en gest som ska göras så snart det går.
                                       Svarshuvuden: X-State (nytt läge till nästa klipp) och X-Resume
                                       (bildrutan i tomgångsloopen där webbläsaren ska fortsätta).
  POST /render?state=S  (tom kropp)  -> stumt klipp som gör färdigt pågående gester, eller 204 om inget återstår.
"""
import argparse
import builtins
import io
import json
import os
import queue
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
MUSETALK = HERE / "MuseTalk"
FPS = 25
BATCH = 8  # lägre minnestopp; kortet delas med Qwen, rösten och Whisper


def load(video: str, name: str):
    """Kör MuseTalks realtime_inference.py utan ljudklipp: laddar modellerna och förbereder videon.
    Returnerar skriptets globala variabler (modellerna) och avataren."""
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    prepared = (MUSETALK / "results" / "v15" / "avatars" / name / "latents.pt").exists()
    cfg = work / f"{name}_server.yaml"
    cfg.write_text(f"{name}:\n  preparation: {not prepared}\n  bbox_shift: 0\n"
                   f"  video_path: \"{Path(video).resolve().as_posix()}\"\n  audio_clips: {{}}\n", encoding="utf-8")
    os.chdir(MUSETALK)
    sys.path.insert(0, str(MUSETALK))
    sys.path.insert(0, str(HERE))
    import musetalk.utils  # noqa: F401
    import mp_preprocessing
    sys.modules["musetalk.utils.preprocessing"] = mp_preprocessing
    import torch
    torch.backends.cudnn.benchmark = True
    builtins.input = lambda prompt="": "y"
    sys.argv = ["realtime_inference.py", "--version", "v15",
                "--unet_model_path", "models/musetalkV15/unet.pth",
                "--unet_config", "models/musetalkV15/musetalk.json",
                "--inference_config", str(cfg), "--batch_size", str(BATCH)]
    g = runpy.run_path("scripts/realtime_inference.py", run_name="__main__")
    return g, g["avatar"]


class Timeline:
    """Var i rörelsebanken tvillingen är. Tomgången loopar; en begärd gest startar vid nästa neutrala punkt
    och när den är klar fortsätter tomgången från samma punkt."""

    def __init__(self, manifest: dict, state: dict):
        self.m = manifest
        self.idle_n = manifest["idle"][1]
        self.bounds = set(b % self.idle_n for b in manifest["bounds"])
        self.c = int(state.get("c", 0)) % self.idle_n   # position i tomgången
        self.g = state.get("g")                          # pågående gest
        self.o = int(state.get("o", 0))                  # bild i den pågående gesten
        self.p = list(state.get("p", []))                # väntande gester

    def state(self) -> dict:
        return {"c": self.c, "g": self.g, "o": self.o, "p": self.p}

    def busy(self) -> bool:
        return bool(self.g or self.p)

    def next(self) -> int:
        if self.g is None and self.p and self.c in self.bounds:
            self.g, self.o = self.p.pop(0), 0
        if self.g:
            start, n = self.m["gestures"][self.g]
            idx = start + self.o
            self.o += 1
            if self.o >= n:
                self.g, self.o = None, 0
            return idx
        idx = self.c
        self.c = (self.c + 1) % self.idle_n
        return idx

    def take(self, n: int) -> list[int]:
        return [self.next() for _ in range(n)]


class Face:
    def __init__(self, video: str, name: str):
        self.manifest = json.loads(Path(video).with_suffix(".json").read_text(encoding="utf-8"))
        self.g, self.avatar = load(video, name)
        self.jobs = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        a = self.avatar
        self.n = len(a.frame_list_cycle) // 2  # MuseTalk lägger till videon baklänges; banken är första halvan
        self.h, self.w = a.frame_list_cycle[0].shape[:2]
        self.h -= self.h % 2
        self.w -= self.w % 2
        self.idle_path = Path(a.avatar_path).resolve() / "idle.mp4"
        if not self.idle_path.exists():
            self._encode((a.frame_list_cycle[i] for i in range(self.manifest["idle"][1])), None, self.idle_path)
        print(f"Ansiktet klart: {self.n} bilder i banken (tomgång {self.manifest['idle'][1]}, "
              f"gester: {', '.join(self.manifest['gestures'])}), {self.w}x{self.h}", flush=True)

    # ---- allt GPU-arbete i en tråd: cuDNN provar ut kärnor per tråd, en ny tråd per anrop gav 40 s per klipp ----
    def _worker(self):
        import torch
        while True:
            self.jobs.get()()
            # Lämna tillbaka PyTorchs reservminne: LM Studio (Qwen) och rösten delar samma 32 GB, och när kortet
            # är nästan fullt flyttar Windows ut delar av Qwen till vanligt RAM, vilket gjorde svaren 5 gånger långsammare.
            torch.cuda.empty_cache()

    def _run(self, fn, *args):
        done, box = threading.Event(), {}

        def job():
            try:
                box["r"] = fn(*args)
            except Exception as e:
                box["e"] = e
            done.set()
        self.jobs.put(job)
        done.wait()
        if "e" in box:
            raise box["e"]
        return box["r"]

    def _encode(self, frames, wav: Path | None, out: Path):
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}",
               "-r", str(FPS), "-i", "pipe:0"]
        if wav:
            cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f[:self.h, :self.w]).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg misslyckades")

    def warm_up(self):
        """Renderingar av tystnad, så att cuDNN:s utprovning är gjord innan första riktiga klippet."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 16000 * 2)
        for k in (1, 2):
            t = time.perf_counter()
            self.render(buf.getvalue(), {"c": 0}, None)
            print(f"uppvärmning {k}: {time.perf_counter() - t:.1f} s", flush=True)

    def render(self, wav_bytes: bytes, state: dict, add: str | None):
        tl = Timeline(self.manifest, state)
        if add and add in self.manifest["gestures"]:
            tl.p.append(add)
        if not wav_bytes:
            if not tl.busy():
                return None, tl
            frames = []
            while tl.busy():
                frames.append(tl.next())
            return self._run(self._silent, frames), tl
        return self._run(self._talk, wav_bytes, tl), tl

    def _silent(self, frames: list[int]) -> bytes:
        out = Path(tempfile.gettempdir()) / f"ansikte-{uuid.uuid4().hex}.mp4"
        try:
            self._encode((self.avatar.frame_list_cycle[i] for i in frames), None, out)
            return out.read_bytes()
        finally:
            out.unlink(missing_ok=True)

    def _talk(self, wav_bytes: bytes, tl: Timeline) -> bytes:
        import torch
        g, a = self.g, self.avatar
        wav = Path(tempfile.gettempdir()) / f"ansikte-{uuid.uuid4().hex}.wav"
        out = wav.with_suffix(".mp4")
        wav.write_bytes(wav_bytes)
        try:
            with torch.no_grad():
                t0 = time.perf_counter()
                feats, length = g["audio_processor"].get_audio_feature(str(wav), weight_dtype=g["weight_dtype"])
                chunks = g["audio_processor"].get_whisper_chunk(
                    feats, g["device"], g["weight_dtype"], g["whisper"], length, fps=FPS,
                    audio_padding_length_left=2, audio_padding_length_right=2)
                order = tl.take(len(chunks))  # vilka bilder i banken klippet byggs på (tomgång och/eller gest)
                latents = [a.input_latent_list_cycle[i] for i in order]

                def frames():
                    k = 0
                    for wb, lb in g["datagen"](chunks, latents, BATCH):
                        bs = lb.shape[0]
                        if bs < BATCH:  # fyll ut: samma form varje gång, annars provar cuDNN ut kärnor igen
                            wb = torch.cat([wb, wb[-1:].expand(BATCH - bs, *wb.shape[1:])])
                            lb = torch.cat([lb, lb[-1:].expand(BATCH - bs, *lb.shape[1:])])
                        feat = g["pe"](wb.to(g["device"]))
                        lb = lb.to(device=g["device"], dtype=g["unet"].model.dtype)
                        pred = g["unet"].model(lb, g["timesteps"], encoder_hidden_states=feat).sample
                        recon = g["vae"].decode_latents(pred.to(dtype=g["vae"].vae.dtype))[:bs]
                        for res in recon:
                            idx = order[k]
                            x1, y1, x2, y2 = a.coord_list_cycle[idx]
                            res = g["cv2"].resize(res.astype(np.uint8), (x2 - x1, y2 - y1))
                            yield g["get_image_blending"](a.frame_list_cycle[idx].copy(), res, [x1, y1, x2, y2],
                                                          a.mask_list_cycle[idx], a.mask_coords_list_cycle[idx])
                            k += 1
                self._encode(frames(), wav, out)
                print(f"klipp: {len(order)} bilder ({len(order) / FPS:.1f} s) på {time.perf_counter() - t0:.2f} s"
                      + (f", gest {tl.g}" if tl.g else ""), flush=True)
            return out.read_bytes()
        finally:
            wav.unlink(missing_ok=True)
            out.unlink(missing_ok=True)


FACE: Face | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/idle.mp4":
            return self._send(200, FACE.idle_path.read_bytes(), "video/mp4")
        if p == "/info":
            m = FACE.manifest
            body = json.dumps({"frames": m["idle"][1], "fps": FPS, "gestures": list(m["gestures"])})
            return self._send(200, body.encode(), "application/json")
        self._send(404, b"", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/render":
            return self._send(404, b"", "text/plain")
        q = parse_qs(u.query)
        raw = q.get("state", ["0"])[0]
        state = json.loads(raw) if raw.startswith("{") else {"c": int(raw)}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        mp4, tl = FACE.render(body, state, q.get("add", [None])[0])
        if mp4 is None:
            return self._send(204, b"", "text/plain", {"X-State": json.dumps(tl.state())})
        self._send(200, mp4, "video/mp4", {"X-State": json.dumps(tl.state()), "X-Resume": str(tl.c)})


def main():
    global FACE
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(HERE / "private" / "rorelsebank.mp4"))
    ap.add_argument("--name", default="robin_bank")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    FACE = Face(str(Path(args.video).resolve()), args.name)
    FACE.warm_up()
    print(f"Ansiktsserver: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
