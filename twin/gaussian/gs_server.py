"""3D-ansiktsserver: Robins TalkingGaussian-modell i realtid, med samma gränssnitt som twin/demo/face_server.py.

Körs i WSL (Ubuntu, conda-miljön twin-gs) och nås från Windows på localhost:8793. Webbservern
(twin/app/server.py) använder den i stället för MuseTalk när TWIN_FACE_URL=http://127.0.0.1:8793.

  GET  /info        {"frames", "fps", "gestures"}   (gester finns inte i 3D-modellen än)
  GET  /idle.mp4    tomgångsloopen
  POST /stream?sid=S&state={"c":N}&final=0|1   kropp: PCM16LE 24 kHz (en ljudbit)
       svar: [4 byte antal] + ([4 byte längd] + JPEG)*, X-State, X-Resume (som face_server.py)

Så funkar det:
- Huvudets läge, kroppen (torso-bilden), blinkningar och ögonbryn tas från ett lugnt avsnitt av inspelningen, spelat
  fram och tillbaka (FRAMES bildrutor). Tomgången och talet följer samma sekvens, så huvudet hoppar aldrig.
- Munnen styrs av HuBERT-features av rösten: 50 per sekund, två per bildruta, och varje bildruta ser 8 bildrutor
  (4 bakåt, 4 framåt; som TalkingGaussian tränades). Ljudbitarna räknas med 1 s bakåtkontext; framåt finns inget
  ljud än i slutet av en bit, där upprepas sista featuren (en bildruta per ljudbit, alltid i takt med ljudet).
- Rendering ca 150-200 bilder/s på 5090; en ljudbit på 1 s tar ca 0,1-0,2 s.

  cd TalkingGaussian && python ../gs_server.py
"""
import copy
import io
import json
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

TG = os.path.abspath(".")
sys.path.insert(0, TG)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from argparse import ArgumentParser  # noqa: E402
from gaussian_renderer import GaussianModel, MotionNetwork, MouthMotionNetwork, render_motion, render_motion_mouth  # noqa: E402
from scene import Scene  # noqa: E402
from utils.camera_utils import loadCamOnTheFly  # noqa: E402

FPS = 25
HALF = 315            # lugnt avsnitt på så många bildrutor, spelat fram och tillbaka -> 630 i loopen
CTX_FRAMES = 25       # bakåtkontext för HuBERT (1 s)
PORT = int(os.environ.get("GS_PORT", "8793"))
D = os.environ.get("GS_DATA", "data/robin")
OUT = os.environ.get("GS_MODEL", "output/robin")


class GS:
    def __init__(self):
        sys.argv = ["gs", "-s", D, "-m", OUT, "--audio_extractor", "hubert"]
        parser = ArgumentParser()
        model, pipeline = ModelParams(parser), PipelineParams(parser)
        parser.add_argument("--iteration", default=-1, type=int)
        args = get_combined_args(parser)
        self.dataset, self.pipe = model.extract(args), pipeline.extract(args)
        with torch.no_grad():
            self.g = GaussianModel(self.dataset.sh_degree)
            self.gm = GaussianModel(self.dataset.sh_degree)
            scene = Scene(self.dataset, self.g, shuffle=False)
            self.mn = MotionNetwork(args=self.dataset).cuda()
            self.mnm = MouthMotionNetwork(args=self.dataset).cuda()
            mp, mot, mpm, motm = torch.load(os.path.join(OUT, "chkpnt_fuse_latest.pth"))
            self.mn.load_state_dict(mot, strict=False)
            self.g.restore(mp, None)
            self.mnm.load_state_dict(motm, strict=False)
            self.gm.restore(mpm, None)
        self.bg = torch.tensor([1, 1, 1] if self.dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
        cams = scene.getTrainCameras()
        start = self._calm_segment(cams)
        seq = list(range(start, start + HALF)) + list(range(start + HALF - 1, start - 1, -1))
        print(f"tomgång: bildruta {start}-{start + HALF} fram och tillbaka ({len(seq)} bilder)", flush=True)
        self.cams = []
        for i in seq:  # bakgrund + kropp och masker en gång per bildruta (snabbt i realtid)
            c = loadCamOnTheFly(copy.deepcopy(cams[i]))
            c.original_image = None
            c.background = c.background.cuda().float() / 255.0
            self.cams.append(c)
        self.lock = threading.Lock()
        self._load_hubert()
        self.silent = self._features(np.zeros(16000 * 2, np.float32))[10]  # [2, 1024]: tyst mun
        self.idle_mp4 = self._render_idle()

    @staticmethod
    def _calm_segment(cams):
        """Det avsnitt där huvudet rör sig minst (men ansiktet syns): position per bild ur kameraläget."""
        pos = np.stack([c.T for c in cams])
        best, start = None, 0
        for s in range(0, len(cams) - HALF, 25):
            seg = pos[s:s + HALF]
            m = np.abs(np.diff(seg, axis=0)).sum() + 5 * seg.std(0).sum()
            if best is None or m < best:
                best, start = m, s
        return start

    def _load_hubert(self):
        from transformers import HubertModel, Wav2Vec2Processor
        self.proc = Wav2Vec2Processor.from_pretrained("facebook/hubert-large-ls960-ft")
        self.hub = HubertModel.from_pretrained("facebook/hubert-large-ls960-ft").cuda().eval().half()

    @torch.no_grad()
    def _features(self, audio16):
        """16 kHz -> [bildrutor, 2, 1024] (som data_utils/hubert.py)."""
        x = self.proc(audio16, return_tensors="pt", sampling_rate=16000).input_values.cuda().half()
        h = self.hub(x).last_hidden_state[0].float().cpu()
        expected = max(0, (x.shape[1] - 80) // 320)
        h = h[:expected] if h.shape[0] >= expected else torch.nn.functional.pad(h, (0, 0, 0, expected - h.shape[0]))
        h = h[: h.shape[0] // 2 * 2]
        return h.reshape(-1, 2, 1024)

    @torch.no_grad()
    def render(self, cam_idx, window):
        """window: [8, 2, 1024] (bildrutorna i-4..i+3). Ger en JPEG."""
        cam = self.cams[cam_idx]
        cam.talking_dict["auds"] = window.permute(0, 2, 1).contiguous()  # [8, 1024, 2]
        pkg = render_motion(cam, self.g, self.mn, self.pipe, self.bg, frame_idx=0)
        pkg_m = render_motion_mouth(cam, self.gm, self.mnm, self.pipe, self.bg, frame_idx=0)
        mouth = pkg_m["render"] + cam.background * (1.0 - pkg_m["alpha"])
        img = pkg["render"] + mouth * (1.0 - pkg["alpha"])
        rgb = (img[:3].clamp(0, 1).permute(1, 2, 0) * 255).byte().cpu().numpy()
        return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    def _render_idle(self):
        import imageio
        win = self.silent[None].repeat(8, 1, 1)
        frames = []
        for i in range(len(self.cams)):
            jpg = self.render(i, win)
            frames.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        imageio.mimwrite(buf, frames, format="mp4", fps=FPS, quality=8, macro_block_size=1)
        return buf.getvalue()

    def stream(self, sess, final):
        due = (sess["samples24"] + (959 if final else 0)) // 960 - sess["frames_out"]
        if due <= 0:
            return []
        f0 = sess["frames_out"]
        ws = max(0, f0 - CTX_FRAMES)
        audio = sess["buf16"][ws * 640:(f0 + due) * 640]
        feats = self._features(audio) if len(audio) >= 400 else torch.zeros(0, 2, 1024)
        new = feats[f0 - ws:f0 - ws + due]
        if new.shape[0] < due:  # sista bildrutan i biten kan sakna en halv feature
            pad = new[-1:] if new.shape[0] else self.silent[None]
            new = torch.cat([new, pad.repeat(due - new.shape[0], 1, 1)])
        sess["feats"] = torch.cat([sess["feats"], new])  # alla features i sessionen, en per bildruta
        F = sess["feats"]
        jpgs = []
        for k in range(due):
            i = f0 + k
            idx = list(range(i - 4, i + 4))
            win = torch.stack([F[j] if 0 <= j < F.shape[0] else (self.silent if j < 0 else F[-1]) for j in idx])
            jpgs.append(self.render(sess["c"] % len(self.cams), win.cuda()))
            sess["c"] = (sess["c"] + 1) % len(self.cams)
        sess["frames_out"] += due
        return jpgs


GSM: GS | None = None
SESSIONS: dict = {}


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
            return self._send(200, GSM.idle_mp4, "video/mp4")
        if p == "/info":
            return self._send(200, json.dumps({"frames": len(GSM.cams), "fps": FPS, "gestures": []}).encode(),
                              "application/json")
        self._send(404, b"", "text/plain")

    def do_POST(self):
        from scipy.signal import resample_poly
        u = urlparse(self.path)
        if u.path != "/stream":
            return self._send(404, b"", "text/plain")
        q = parse_qs(u.query)
        sid, final = q["sid"][0], q.get("final", ["0"])[0] == "1"
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        sess = SESSIONS.get(sid)
        if sess is None:
            raw = q.get("state", ["0"])[0]
            c = json.loads(raw).get("c", 0) if raw.startswith("{") else int(raw)
            sess = SESSIONS[sid] = {"c": int(c) % len(GSM.cams), "buf16": np.zeros(0, np.float32), "samples24": 0,
                                    "frames_out": 0, "feats": torch.zeros(0, 2, 1024), "t": time.time()}
        if body:
            pcm = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768
            sess["buf16"] = np.concatenate([sess["buf16"], resample_poly(pcm, 2, 3).astype(np.float32)])
            sess["samples24"] += len(pcm)
        t0 = time.perf_counter()
        with GSM.lock:
            jpgs = GSM.stream(sess, final)
        if final:
            SESSIONS.pop(sid, None)
        for k in [k for k, s in SESSIONS.items() if time.time() - s["t"] > 300]:
            SESSIONS.pop(k, None)
        if jpgs:
            print(f"ström {sid[:6]}: {len(jpgs)} bilder på {time.perf_counter() - t0:.2f} s", flush=True)
        data = struct.pack("<I", len(jpgs)) + b"".join(struct.pack("<I", len(j)) + j for j in jpgs)
        self._send(200, data, "application/octet-stream",
                   {"X-State": json.dumps({"c": sess["c"]}), "X-Resume": str(sess["c"]), "X-Frames": str(len(jpgs))})


def main():
    global GSM
    t = time.time()
    GSM = GS()
    print(f"3D-ansikte: http://127.0.0.1:{PORT} (startade på {time.time() - t:.0f} s)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
