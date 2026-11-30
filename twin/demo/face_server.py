"""Ansiktsserver: MuseTalk i minnet, ljud in -> videoklipp av Robin ut. Körs i twin/demo/.venv (PyTorch + CUDA).

  .venv\\Scripts\\python.exe face_server.py --video private\\robin_tomgang.mp4 --name robin_live

Första gången förbereds videon (ansiktsrutor, masker, latenter, ca 1 min). Sedan:
  GET  /idle.mp4                 tomgångsvideon fram och tillbaka (den loop klippen bygger på), utan ljud
  POST /render?start=N  (wav)    -> mp4 (h264 + aac) där munnen följer ljudet, med start i tomgångsbild N.
                                    Svarshuvudet X-Frames anger antal bilder, så nästa klipp kan börja där.
"""
import argparse
import builtins
import os
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
MUSETALK = HERE / "MuseTalk"
FPS = 25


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
                "--inference_config", str(cfg), "--batch_size", "16"]
    g = runpy.run_path("scripts/realtime_inference.py", run_name="__main__")
    return g, g["avatar"]


class Face:
    def __init__(self, video: str, name: str):
        self.g, self.avatar = load(video, name)
        self.lock = threading.Lock()
        import queue
        self.jobs = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        a = self.avatar
        self.n = len(a.frame_list_cycle)
        self.h, self.w = a.frame_list_cycle[0].shape[:2]
        self.h -= self.h % 2
        self.w -= self.w % 2
        self.idle_path = Path(a.avatar_path).resolve() / "idle.mp4"
        if not self.idle_path.exists():
            self._encode(iter(a.frame_list_cycle), None, self.idle_path)
        print(f"Ansiktet klart: {self.n} bilder i loopen, {self.w}x{self.h}", flush=True)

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

    def render(self, wav_bytes: bytes, start: int) -> tuple[bytes, int]:
        """Allt GPU-arbete körs i en och samma tråd. cuDNN provar ut sina snabbaste kärnor per tråd
        (cudnn.benchmark), så en ny tråd per anrop gjorde varje klipp 40 s långsamt i stället för 3 s."""
        done = threading.Event()
        box = {}

        def job():
            try:
                box["r"] = self._render(wav_bytes, start)
            except Exception as e:
                box["e"] = e
            done.set()
        self.jobs.put(job)
        done.wait()
        if "e" in box:
            raise box["e"]
        return box["r"]

    def _worker(self):
        while True:
            self.jobs.get()()

    def warm_up(self):
        """En rendering av en sekund tystnad, så att utprovningen är gjord innan första riktiga klippet."""
        import io
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 16000 * 2)
        for n in (1, 2):
            t = time.perf_counter()
            self.render(buf.getvalue(), 0)
            print(f"uppvärmning {n}: {time.perf_counter() - t:.1f} s", flush=True)

    def _render(self, wav_bytes: bytes, start: int) -> tuple[bytes, int]:
        import torch
        g, a = self.g, self.avatar
        tmp = Path(tempfile.gettempdir())
        wav = tmp / f"ansikte-{uuid.uuid4().hex}.wav"
        out = wav.with_suffix(".mp4")
        wav.write_bytes(wav_bytes)
        try:
            with self.lock, torch.no_grad():
                T = {"ljud": 0.0, "unet": 0.0, "blend": 0.0}
                t = time.perf_counter()
                feats, length = g["audio_processor"].get_audio_feature(str(wav), weight_dtype=g["weight_dtype"])
                chunks = g["audio_processor"].get_whisper_chunk(
                    feats, g["device"], g["weight_dtype"], g["whisper"], length, fps=FPS,
                    audio_padding_length_left=2, audio_padding_length_right=2)
                n = len(chunks)
                T["ljud"] = time.perf_counter() - t
                # Latenterna roteras så att klippet börjar i tomgångsbild `start`.
                order = [(start + i) % self.n for i in range(self.n)]
                latents = [a.input_latent_list_cycle[i] for i in order]

                def frames():
                    k = 0
                    for wb, lb in g["datagen"](chunks, latents, 16):
                        t = time.perf_counter()
                        bs = lb.shape[0]
                        if bs < 16:  # fyll ut: samma form varje gång, annars provar cuDNN ut kärnor igen
                            wb = torch.cat([wb, wb[-1:].expand(16 - bs, *wb.shape[1:])])
                            lb = torch.cat([lb, lb[-1:].expand(16 - bs, *lb.shape[1:])])
                        feat = g["pe"](wb.to(g["device"]))
                        lb = lb.to(device=g["device"], dtype=g["unet"].model.dtype)
                        pred = g["unet"].model(lb, g["timesteps"], encoder_hidden_states=feat).sample
                        recon = g["vae"].decode_latents(pred.to(dtype=g["vae"].vae.dtype))[:bs]
                        T["unet"] += time.perf_counter() - t
                        for res in recon:
                            t = time.perf_counter()
                            idx = (start + k) % self.n
                            x1, y1, x2, y2 = a.coord_list_cycle[idx]
                            res = g["cv2"].resize(res.astype(np.uint8), (x2 - x1, y2 - y1))
                            img = g["get_image_blending"](a.frame_list_cycle[idx].copy(), res, [x1, y1, x2, y2],
                                                          a.mask_list_cycle[idx], a.mask_coords_list_cycle[idx])
                            T["blend"] += time.perf_counter() - t
                            yield img
                            k += 1
                t = time.perf_counter()
                self._encode(frames(), wav, out)
                total = time.perf_counter() - t
                print("  " + ", ".join(f"{k} {v:.2f}s" for k, v in T.items()) + f", totalt {total:.2f}s", flush=True)
            return out.read_bytes(), n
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
            return self._send(200, f'{{"frames": {FACE.n}, "fps": {FPS}}}'.encode(), "application/json")
        self._send(404, b"", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/render":
            return self._send(404, b"", "text/plain")
        start = int(parse_qs(u.query).get("start", ["0"])[0]) % FACE.n
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        t0 = time.perf_counter()
        mp4, n = FACE.render(body, start)
        print(f"klipp: {n} bilder ({n / FPS:.1f} s) på {time.perf_counter() - t0:.2f} s", flush=True)
        self._send(200, mp4, "video/mp4", {"X-Frames": str(n)})


def main():
    global FACE
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(HERE / "private" / "robin_tomgang.mp4"))
    ap.add_argument("--name", default="robin_live")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    video = str(Path(args.video).resolve())
    FACE = Face(video, args.name)
    FACE.warm_up()
    print(f"Ansiktsserver: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
