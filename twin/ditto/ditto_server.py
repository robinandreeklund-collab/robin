"""Ansiktsserver med Ditto: Robins studioporträtt animeras bildruta för bildruta (LivePortrait-familjen), i stället för
att spela upp och byta mellan videoklipp. Samma gränssnitt som MuseTalk-servern (twin/demo/face_server.py), så att
appen byter med TWIN_FACE_URL=http://127.0.0.1:8793.

  .venv\\Scripts\\python.exe ditto_server.py [--port 8793] [--bild private\\robin_studio.png] [--steg 10]

Realtid:
  ljud (PCM16 24 kHz i bitar) -> 16 kHz -> Hubert i bitar om 5 bildrutor (0,28 s framförhållning) -> rörelsemodellen
  (LMDM, diffusion över ett fönster om 80 bildrutor) från rörelsetillståndet i senaste visade bild -> gester och miner
  som rörelsekurvor (rorelser.py) -> sammanfogning, warp, avkodning, inklistring -> JPEG.
Tomgång: genereras av Ditto själv på tystnad (andning, blinkningar, små rörelser), med rörelsetillståndet sparat för
varje bild. Talet börjar i tomgångsbildens tillstånd (inget hopp) och slutar i den tomgångsbild som ligger närmast.

  GET  /info, /idle.mp4         POST /stream?sid=&state=&add=&final=&w=&q=   POST /render?state=  (wav -> mp4)
  POST /react?g=lyssna_nick&from=<tomgångsbild>  lyssnarläget: kort reaktion på tomgången (rorelser.LYSSNA)

Installation (Windows, 5090): git clone https://github.com/antgroup/ditto-talkinghead i twin/ditto/, vikterna från
Hugging Face (digital-avatar/ditto-talkinghead: ditto_cfg/ och ditto_pytorch/) i ditto-talkinghead/checkpoints/, venv med
torch cu128 + librosa tqdm filetype imageio opencv-python-headless scikit-image cython imageio-ffmpeg colored einops
onnxruntime-gpu mediapipe huggingface_hub soundfile scipy. Ersätt core/utils/blend/__init__.py med en numpy-version
(Cython-modulen kräver en C-kompilator): blend_images_cy(mask, warped, rgb, result) = mask*warped + (1-mask)*rgb.
"""
import argparse
import io
import json
import os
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

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE / "ditto-talkinghead"
PRIV = HERE / "private"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
os.chdir(REPO)
import torch  # noqa: E402
from stream_pipeline_offline import StreamSDK  # noqa: E402

torch.backends.cudnn.benchmark = True  # faltningarna provas ut en gång: snabbaste algoritmen för våra former

import rorelser  # noqa: E402

FPS = 25
HOP = 640                    # ljudprov per bildruta vid 16 kHz
LOOKAHEAD = 7                # Hubert-bitens framförhållning i bildrutor (5 nya + 2 framåt)
SPLIT = 6480                 # Hubert-fönster i prov
PREFIX = SPLIT - 4480        # nollor före ljudet (som Dittos offline-wav2feat)
FUSE = 6                     # bildrutor som tonas mot förra fönstrets plan
TOMGANG_S = 24
MIN_BIT = 12                 # minst så många bilder per körning av rörelsemodellen (utom sista biten)
JPEG_W, JPEG_Q = 696, 88


class Motor:
    def __init__(self, bild: str, steg: int):
        sdk = StreamSDK("./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "./checkpoints/ditto_pytorch")
        sdk.setup(bild, str(PRIV / "_setup.mp4"), sampling_timesteps=steg)
        try:  # setup startar Dittos trådar och videoskrivare; vi använder bara delarna
            sdk.close()
        except Exception:
            pass
        self.sdk = sdk
        si = sdk.source_info
        self.x_s_info, self.f_s = si["x_s_info_lst"][0], si["f_s_lst"][0]
        self.M, self.rgb = si["M_c2o_lst"][0], si["img_rgb_lst"][0]
        self.a2m, self.ch, self.ms = sdk.audio2motion, sdk.condition_handler, sdk.motion_stitch
        self.seq = self.a2m.seq_frames
        h, w = self.rgb.shape[:2]
        self.cw = int(round(h * 3 / 4)) // 2 * 2  # 3:4 som appen
        self.x0 = (w - self.cw) // 2
        self.h = h
        # Inklistringen förberedd en gång (källbilden och dess placering är fasta): masken och rutan runt ansiktet,
        # så att bara ansiktsrutan behöver vridas in och blandas per bild (Dittos version gjorde hela bilden: 25 ms)
        from core.utils.get_mask import get_mask
        mask = np.ascontiguousarray(get_mask(512, 512, 0.9, 0.9)[:, :, 0]).astype(np.float32)
        mw = cv2.warpAffine(mask, self.M[:2, :], dsize=(w, h), flags=cv2.INTER_LINEAR).clip(0, 1)
        ys, xs = np.where(mw > 1e-3)
        self.ry0, self.ry1, self.rx0, self.rx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        self.mw = np.ascontiguousarray(mw[self.ry0:self.ry1, self.rx0:self.rx1])
        self.mw_inv = np.ascontiguousarray(1 - self.mw)
        self.M_roi = self.M[:2, :].astype(np.float64).copy()
        self.M_roi[:, 2] -= [self.rx0, self.ry0]
        self.bas = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)
        self.rgb_roi = np.ascontiguousarray(self.rgb[self.ry0:self.ry1, self.rx0:self.rx1])
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=6)
        self.lock = threading.Lock()
        self.tyst_feat = self._hubert(np.zeros(SPLIT, np.float32))[0]  # en bildrutas ljudfunktion för tystnad
        self.ms.d0 = None
        self.idle_frames, self.idle_kp = self._tomgang()

    # ---- delar ----
    def _hubert(self, window: np.ndarray) -> np.ndarray:
        return self.sdk.wav2feat.w2f(window.astype(np.float32))  # (5, 1024)

    def feats(self, buf: np.ndarray, k: int, final: bool) -> tuple[np.ndarray, int]:
        """Ljudfunktioner från bildruta k och framåt, så långt ljudet räcker (eller till slutet om final)."""
        out = []
        k_old = k
        n_total = int(np.ceil(len(buf) / HOP)) if final else None
        while True:
            need = k * HOP + SPLIT - PREFIX
            if not final and need > len(buf):
                break
            if final and k >= n_total:
                break
            s = k * HOP - PREFIX
            seg = buf[max(0, s):s + SPLIT]
            seg = np.concatenate([np.zeros(max(0, -s), np.float32), seg])
            seg = np.pad(seg, (0, SPLIT - len(seg)))
            out.append(self._hubert(seg))
            k += 5
        if not out:
            return np.zeros((0, 1024), np.float32), k
        f = np.concatenate(out)
        if final:  # sista biten var utfylld med tystnad: bara bildrutor som har ljud
            f = f[:max(0, n_total - k_old)]
            k = k_old + len(f)
        return f, k

    def motion(self, feat: np.ndarray, kp_cond: np.ndarray, plan: np.ndarray | None) -> np.ndarray:
        """Rörelsen för bildrutorna i feat (högst 80), från rörelsetillståndet kp_cond; tonas mot förra planen."""
        n = len(feat)
        f = feat if n >= self.seq else np.concatenate([feat, np.repeat(feat[-1:] if n else self.tyst_feat[None],
                                                                       self.seq - n, 0)])
        cond = self.ch(f[:self.seq], 0)[None]
        with torch.no_grad():
            pred = self.a2m.lmdm(kp_cond, cond, self.a2m.sampling_timesteps)[0]  # (80, 265)
        if plan is not None and len(plan):
            m = min(FUSE, len(plan), self.seq)
            a = (np.arange(m, dtype=np.float32) / m)[:, None]
            pred[:m] = plan[:m] * (1 - a) + pred[:m] * a
        return pred

    def gpu_batch(self, kp_rows: np.ndarray, ctrls: list[dict], bs: int = 5) -> list[np.ndarray]:
        """Som gpu() men för många bilder: warp och avkodning i satser direkt på grafikkortet (Dittos omslag skickade
        varje bilds 4 MB-funktion fram och tillbaka via processorn, en bild i taget)."""
        if not hasattr(self, "fs_t"):  # fp16 på riktigt + cuDNN-utprovning: 29 -> 13 ms per bild (mätt)
            self.fs_t = torch.from_numpy(self.f_s).cuda().half()
            self.warp_m = self.sdk.warp_f3d.warp_net.model.half()
            self.dec_m = self.sdk.decode_f3d.decoder.model.half()
        xs_l, xd_l = [], []
        for r, c in zip(kp_rows, ctrls):
            x_d_info = self.a2m.cvt_fmt(r[None, None])[0]
            x_s, x_d = self.ms(self.x_s_info, x_d_info, **c)
            xs_l.append(x_s)
            xd_l.append(x_d)
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(xd_l), bs):
                xs = torch.from_numpy(np.concatenate(xs_l[i:i + bs])).cuda().half()
                xd = torch.from_numpy(np.concatenate(xd_l[i:i + bs])).cuda().half()
                b = xd.shape[0]
                if b < bs:  # alltid samma satsstorlek: annars provar cuDNN ut algoritmerna igen för varje ny form
                    xs = torch.cat([xs, xs[-1:].expand(bs - b, *xs.shape[1:])])
                    xd = torch.cat([xd, xd[-1:].expand(bs - b, *xd.shape[1:])])
                f3d = self.warp_m(self.fs_t.expand(bs, *self.fs_t.shape[1:]), xs, xd)
                img = self.dec_m(f3d)[:b].float().clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
                out.extend(img)
        return out

    def gpu(self, kp_row: np.ndarray, ctrl: dict) -> np.ndarray:
        """Grafikkortsdelen: sammanfogning, warp, avkodning -> ansiktsrutan 512x512 (RGB)."""
        x_d_info = self.a2m.cvt_fmt(kp_row[None, None])[0]
        with torch.no_grad():
            x_s, x_d = self.ms(self.x_s_info, x_d_info, **ctrl)
            f3d = self.sdk.warp_f3d(self.f_s, x_s, x_d)
            return self.sdk.decode_f3d(f3d)

    def post(self, img: np.ndarray) -> np.ndarray:
        """Processordelen (körs parallellt): ansiktsrutan in i bilden, 3:4-utsnitt, BGR."""
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        wr = cv2.warpAffine(img, self.M_roi, dsize=(self.rx1 - self.rx0, self.ry1 - self.ry0), flags=cv2.INTER_LINEAR)
        roi = cv2.blendLinear(wr, self.rgb_roi, self.mw, self.mw_inv)
        f = self.bas.copy()
        f[self.ry0:self.ry1, self.rx0:self.rx1] = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
        return f[:, self.x0:self.x0 + self.cw]

    def render(self, kp_row: np.ndarray, ctrl: dict) -> np.ndarray:
        return self.post(self.gpu(kp_row, ctrl))

    def _tomgang(self):
        """Tomgångsloop: Ditto på tystnad, med rörelsetillstånden; slutet tonas mot början (sömlös loop)."""
        t0 = time.time()
        buf = np.zeros(TOMGANG_S * 16000, np.float32)
        feat, _ = self.feats(buf, 0, True)
        kp = self.a2m.s_kp_cond.copy()
        rows, plan = [], None
        for s in range(0, len(feat), self.seq - 10):
            pred = self.motion(feat[s:s + self.seq], kp, plan)
            take = min(self.seq - 10, len(feat) - s)
            rows.append(pred[:take])
            plan = pred[take:]
            kp = pred[take - 1:take]
        kps = np.concatenate(rows)
        L = 20  # sömlös loop: sista L bilderna glider mot de första
        a = (np.arange(L, dtype=np.float32) / L)[:, None]
        kps[-L:] = kps[-L:] * (1 - a) + kps[:L] * a
        frames = [f.result() for f in [self.pool.submit(self.post, im) for im in self.gpu_batch(kps, [{}] * len(kps))]]
        out = PRIV / "ditto_idle.mp4"
        self.encode(frames, None, out)
        print(f"tomgång: {len(frames)} bilder på {time.time() - t0:.0f} s", flush=True)
        return frames, kps

    def nearest_idle(self, kp_row: np.ndarray) -> int:
        d = np.abs(self.idle_kp[:, :202] - kp_row[None, :202]).mean(1)
        return int(np.argmin(d))

    def encode(self, frames, wav: Path | None, out: Path):
        h, w = frames[0].shape[:2]
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
               "-i", "pipe:0"]
        if wav:
            cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-g", "5", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
        p.wait()


class Session:
    def __init__(self, motor: Motor, c: int):
        self.m = motor
        self.buf = np.zeros(0, np.float32)
        self.feat = np.zeros((0, 1024), np.float32)
        self.k = 0               # nästa ljudfunktionsbild att räkna
        self.E = 0               # bildrutor som skickats
        self.kp = motor.idle_kp[c % len(motor.idle_kp)][None].copy()  # talet börjar i tomgångsbildens tillstånd
        self.plan = None
        self.gester: list[tuple[str, int]] = []
        self.t = time.time()

    def add(self, g: str):
        g = g.lstrip("!")
        if g in rorelser.GESTER:
            self.gester.append((g, self.E))

    def step(self, pcm24: bytes, final: bool) -> list[np.ndarray]:
        from scipy.signal import resample_poly
        m = self.m
        if pcm24:
            x = np.frombuffer(pcm24, "<i2").astype(np.float32) / 32768
            self.buf = np.concatenate([self.buf, resample_poly(x, 2, 3).astype(np.float32)])
        f, self.k = m.feats(self.buf, self.k, final)
        self.feat = np.concatenate([self.feat, f])
        due = len(self.feat) - self.E
        if final:  # gör klart gester som pågår, med tystnad
            slut = max([s + rorelser.langd(g) for g, s in self.gester] + [len(self.feat)])
            if slut > len(self.feat):
                self.feat = np.concatenate([self.feat, np.repeat(m.tyst_feat[None], slut - len(self.feat), 0)])
                due = len(self.feat) - self.E
        out = []
        if not final and due < MIN_BIT:  # rörelsemodellen kostar lika mycket för 3 som för 30 bilder: samla ihop
            return out
        while due > 0:
            n = min(due, m.seq - 10)
            pred = m.motion(self.feat[self.E:self.E + m.seq], self.kp, self.plan)
            ctrl = rorelser.kurvor(n, self.gester, start=self.E)
            imgs = m.gpu_batch(pred[:n], [ctrl.get(self.E + i, {}) for i in range(n)])  # satsvis på grafikkortet
            out.extend(m.pool.submit(m.post, im) for im in imgs)  # inklistringen parallellt
            self.plan = pred[n:]
            self.kp = pred[n - 1:n]
            self.E += n
            due -= n
        return [f.result() for f in out]


M: Motor | None = None
SESS: dict[str, Session] = {}

# Allt grafikkortsarbete i EN tråd: cuDNN provar ut algoritmerna per tråd, och ThreadingHTTPServer gör en ny tråd per
# förfrågan (gav 12 s för 10 bilder i stället för 0,3 s; samma fälla som MuseTalk-servern hade).
import queue as _queue  # noqa: E402

_JOBS: "_queue.Queue" = _queue.Queue()


def _gpu_worker():
    while True:
        fn, done, box = _JOBS.get()
        try:
            box["r"] = fn()
        except Exception as e:  # noqa: BLE001
            box["e"] = e
        done.set()


def gpu_run(fn):
    done, box = threading.Event(), {}
    _JOBS.put((fn, done, box))
    done.wait()
    if "e" in box:
        raise box["e"]
    return box["r"]


def jpg(f, w, q):
    h0, w0 = f.shape[:2]
    if w and w < w0:
        f = cv2.resize(f, (w, int(h0 * w / w0) // 2 * 2), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


class H(BaseHTTPRequestHandler):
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
            return self._send(200, (PRIV / "ditto_idle.mp4").read_bytes(), "video/mp4")
        if p == "/info":
            body = {"frames": len(M.idle_kp), "fps": FPS, "gestures": rorelser.GESTER,
                    "lyssna": {g: rorelser.langd(g) + 2 for g in rorelser.LYSSNA}}  # bilder per reaktion (/react)
            return self._send(200, json.dumps(body).encode(), "application/json")
        self._send(404, b"", "text/plain")

    def _state(self, q):
        raw = q.get("state", ["0"])[0]
        return json.loads(raw).get("c", 0) if raw.startswith("{") else int(raw)

    def do_POST(self):
        import struct
        u = urlparse(self.path)
        q = parse_qs(u.query)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if u.path == "/stream":
            sid, final = q["sid"][0], q.get("final", ["0"])[0] == "1"
            w = int(q["w"][0]) if q.get("w") else JPEG_W
            qual = int(q["q"][0]) if q.get("q") else JPEG_Q
            t0 = time.perf_counter()
            def job():
                s = SESS.get(sid)
                if s is None:
                    s = SESS[sid] = Session(M, self._state(q))
                if q.get("add"):
                    s.add(q["add"][0])
                return s, s.step(body, final)
            s, frames = gpu_run(job)
            resume = M.nearest_idle(s.kp[0]) if final else 0
            if final:
                SESS.pop(sid, None)
            for k in [k for k, v in SESS.items() if time.time() - v.t > 300]:
                SESS.pop(k, None)
            jpgs = list(M.pool.map(lambda f: jpg(f, w, qual), frames))
            if jpgs:
                print(f"ström {sid[:6]}: {len(jpgs)} bilder på {time.perf_counter() - t0:.2f} s", flush=True)
            data = struct.pack("<I", len(jpgs)) + b"".join(struct.pack("<I", len(j)) + j for j in jpgs)
            return self._send(200, data, "application/octet-stream",
                              {"X-State": json.dumps({"c": resume}), "X-Resume": str(resume), "X-Frames": str(len(jpgs))})
        if u.path == "/react":  # lyssnarläget: en kort reaktion ovanpå tomgången, från tomgångsbild 'from'
            g = q.get("g", ["lyssna_nick"])[0]
            if g not in rorelser.GESTER:
                return self._send(400, b"okand gest", "text/plain")
            N = len(M.idle_kp)
            c = int(q.get("from", ["0"])[0]) % N
            w = int(q["w"][0]) if q.get("w") else JPEG_W
            qual = int(q["q"][0]) if q.get("q") else JPEG_Q
            L = rorelser.langd(g) + 2
            t0 = time.perf_counter()

            def job():  # samma rörelsetillstånd som tomgången (inget hopp), bara gesten ovanpå
                kps = M.idle_kp[[(c + i) % N for i in range(L)]]
                ctrl = rorelser.kurvor(L, [(g, 0)], 0)
                return M.gpu_batch(kps, [ctrl.get(i, {}) for i in range(L)])
            imgs = gpu_run(job)
            frames = list(M.pool.map(M.post, imgs))
            jpgs = list(M.pool.map(lambda f: jpg(f, w, qual), frames))
            print(f"reaktion {g}: {len(jpgs)} bilder på {time.perf_counter() - t0:.2f} s", flush=True)
            data = struct.pack("<I", len(jpgs)) + b"".join(struct.pack("<I", len(j)) + j for j in jpgs)
            return self._send(200, data, "application/octet-stream",
                              {"X-Start": str(c), "X-Resume": str((c + L) % N), "X-Frames": str(len(jpgs))})
        if u.path == "/render":  # hela ljudet -> mp4 (provet och reservvägen)
            add = q.get("add", [None])[0]
            wav = Path(tempfile.gettempdir()) / f"ditto-{uuid.uuid4().hex}.wav"
            wav.write_bytes(body)

            def job():
                s = Session(M, self._state(q))
                if add:
                    s.add(add)
                frames = []
                if body:
                    with wave.open(str(wav)) as wf:
                        sr, ch = wf.getframerate(), wf.getnchannels()
                        x = np.frombuffer(wf.readframes(wf.getnframes()), "<i2")
                    if ch > 1:
                        x = x.reshape(-1, ch).mean(1).astype("<i2")
                    if sr != 24000:
                        from scipy.signal import resample_poly
                        x = (resample_poly(x.astype(np.float32), 24000, sr)).clip(-32768, 32767).astype("<i2")
                    frames = s.step(x.tobytes(), True)
                return s, frames
            s, frames = gpu_run(job)
            resume = M.nearest_idle(s.kp[0])
            out = wav.with_suffix(".mp4")
            M.encode(frames or M.idle_frames[:1], wav if body else None, out)
            data = out.read_bytes()
            wav.unlink(missing_ok=True)
            out.unlink(missing_ok=True)
            return self._send(200, data, "video/mp4", {"X-State": json.dumps({"c": resume}), "X-Resume": str(resume)})
        self._send(404, b"", "text/plain")


def main():
    global M
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--bild", default=str(PRIV / "robin_studio.png"))
    ap.add_argument("--steg", type=int, default=6)  # diffusionssteg i rörelsemodellen (10: 190 ms per fönster)
    a = ap.parse_args()
    threading.Thread(target=_gpu_worker, daemon=True).start()
    M = gpu_run(lambda: Motor(str(Path(a.bild).resolve()), a.steg))  # skapas i GPU-tråden (cuDNN-utprovningen där)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"Ditto-ansiktsserver: http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
