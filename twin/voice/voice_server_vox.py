"""Talserver med VoxCPM2 (OpenBMB, Apache-2.0): Robins röst, svenska. Samma gränssnitt för tal som voice_server.py,
som nu bara sköter igenkänningen (--bara-igenkanning). Körs i prov_modeller/.venv_voxcpm (med triton-windows, så att
torch.compile fungerar: första ljudet 0,10 s och realtidsfaktor 0,24, mot 0,21 s och 0,85 utan).

Valdes 2026-12-02 i Robins blindtest (C av A/B/C) och låg närmast hans röst i talarverifieringen (0,955 mot
Chatterbox 0,940; taket, riktig Robin mot riktig Robin, 0,96). Rösten klonas ur referensklippet (+ dess utskrift);
humören från skills använder sitt eget klipp i ljud/humor/<humör>.wav när det finns.

  prov_modeller\\.venv_voxcpm\\Scripts\\python.exe voice_server_vox.py   (port 8797)

  POST /say_stream?humor=   text -> [4 byte längd][PCM16LE 24 kHz]... bit för bit
  POST /say                 text -> wav (24 kHz)
"""
import argparse
import io
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
# Referensen som modellen fortsätter från. Den måste sluta i en paus efter ett helt ord: det gamla klippet klipptes
# mitt i "hemmakväll" (15,00 s), och modellen gjorde färdigt ordet först, så varje svar började med "mhheh"
# (2026-12-02: 17,64 s, slutar efter "...för mig och barnen." i pausen; det gamla ligger kvar som *_15s_gammal).
REF = HERE / "ljud" / "referens_video.wav"
REF_TEXT = (HERE / "ljud" / "referens_video.txt").read_text(encoding="utf-8").strip()
HUMOR_DIR = HERE / "ljud" / "humor"
SR_UT = 24000
LOCK = threading.Lock()
M = None


def ref_for(humor: str) -> str:
    f = HUMOR_DIR / f"{humor}.wav"
    return str(f if f.exists() else REF)


KV_LANGD = int(__import__("os").environ.get("VOX_KV", "2048"))


def kort_cache(m):
    """VoxCPM2 lägger upp en statisk KV-cache på 8192 positioner, och varje ljudsteg räknar uppmärksamhet över alla och
    kopierar hela cachen per lager. Ett långt yttrande med referensen använder ~450 positioner. 2048 gav RTF 0,138 mot
    0,226 (39 % snabbare, research/stacken-under-huven-2026-12-06.md steg 2)."""
    tm = m.tts_model
    dt = tm.base_lm.kv_cache.kv_cache.dtype
    tm.base_lm.setup_cache(1, KV_LANGD, tm.device, dt)
    tm.residual_lm.setup_cache(1, KV_LANGD, tm.device, dt)


_PROMPT: dict = {}  # (referens, utskrift, humörklipp) -> VoxCPM:s promptcache


STEG = int(__import__('os').environ.get('VOX_STEG', '8'))  # brussteg per ljudbit (LocDiT): 8 lika bra som 10 i mat_rost.py, RTF 0,139 mot 0,156
CFG = float(__import__('os').environ.get('VOX_CFG', '2.0'))


def _strom(text: str, kw: dict, steg: int | None = None, cfg: float | None = None):
    """VoxCPM:s strömning med promptcachen byggd en gång per röst och humör. generate_streaming byggde om den vid
    varje fras: läste och kodade om referensklippet (17,6 s) och humörklippet genom ljudkodaren innan första ljudet."""
    import re as _re
    text = _re.sub(r"\s+", " ", text.replace("\n", " "))
    try:
        nyckel = tuple(sorted(kw.items()))
        if kw and nyckel not in _PROMPT:
            _PROMPT[nyckel] = M.tts_model.build_prompt_cache(prompt_text=kw.get("prompt_text"),
                                                             prompt_wav_path=kw.get("prompt_wav_path"),
                                                             reference_wav_path=kw.get("reference_wav_path"))
        gen = M.tts_model._generate_with_prompt_cache(target_text=text, prompt_cache=_PROMPT.get(nyckel) if kw else None,
                                                      min_len=2, max_len=4096, inference_timesteps=steg or STEG, cfg_value=cfg or CFG,
                                                      retry_badcase=False, streaming=True)
    except Exception as e:  # noqa: BLE001 - som förut om något i den interna vägen har ändrats
        print("röst: promptcachen gick inte, kör utan:", e, flush=True)
        yield from M.generate_streaming(text=text, cfg_value=cfg or CFG, inference_timesteps=steg or STEG, **kw)
        return
    try:
        for wav, _, _ in gen:
            yield wav.squeeze(0).cpu().numpy()
    finally:
        gen.close()


def tala(text: str, humor: str = "neutral", roll: str = "robin", steg: int | None = None, cfg: float | None = None):
    """Ger ljudbitar (float32, 24 kHz) medan de genereras. roll: "robin" (hans klonade röst) eller en annan röst
    med ett eget referensklipp i ljud/roller/<roll>.wav (+ .txt); finns inget klipp används modellens egen röst."""
    text = text.strip()
    if text.endswith((",", ";")):
        text = text[:-1] + "."
    sr = M.tts_model.sample_rate
    if roll == "robin":
        kw = dict(prompt_wav_path=str(REF), prompt_text=REF_TEXT, reference_wav_path=ref_for(humor))
    else:
        rf = HERE / "ljud" / "roller" / f"{roll}.wav"
        kw = dict(reference_wav_path=str(rf)) if rf.exists() else {}
    with LOCK, torch.no_grad():
        borjat = False
        for c in _strom(text, kw, steg, cfg):
            w = np.asarray(c, np.float32).squeeze()
            w = resample_poly(w, SR_UT, sr).astype(np.float32) if sr != SR_UT else w
            if not borjat:  # modellen börjar ibland med upp till 1,2 s helt tyst ljud: hoppa över det (60 ms kvar)
                nz = np.flatnonzero(np.abs(w) > 0.003)
                if not len(nz):
                    continue
                w = w[max(0, nz[0] - int(0.06 * SR_UT)):]
                borjat = True
            yield w
        torch.cuda.empty_cache()  # kortet delas med hjärnan, ansiktet och hörseln


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"ok": true, "modell": "voxcpm2"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        u = urlparse(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        humor = parse_qs(u.query).get("humor", ["neutral"])[0]
        roll = parse_qs(u.query).get("roll", ["robin"])[0]
        steg = int(parse_qs(u.query)["steg"][0]) if "steg" in parse_qs(u.query) else None  # prov: mat_rost.py
        cfg = float(parse_qs(u.query)["cfg"][0]) if "cfg" in parse_qs(u.query) else None
        if u.path == "/reload_humor":  # klippen läses vid varje anrop, inget att ladda om
            return self._json(b'{"ok": true}')
        if u.path not in ("/say_stream", "/say"):
            self.send_response(404)
            self.end_headers()
            return
        text = body.decode("utf-8")
        t0, forsta, ljud_s = time.perf_counter(), None, 0.0
        if u.path == "/say_stream":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            for w in tala(text, humor, roll, steg, cfg):
                forsta = forsta or time.perf_counter() - t0
                ljud_s += len(w) / SR_UT
                pcm = (np.clip(w, -1, 1) * 32767).astype("<i2").tobytes()
                try:
                    self.wfile.write(struct.pack("<I", len(pcm)) + pcm)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
        else:
            delar = list(tala(text, humor, roll, steg, cfg))
            forsta = time.perf_counter() - t0
            w = np.concatenate(delar) if delar else np.zeros(1, np.float32)
            ljud_s = len(w) / SR_UT
            buf = io.BytesIO()
            sf.write(buf, w, SR_UT, format="WAV", subtype="PCM_16")
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        print(f"röst (voxcpm, {humor}): första {forsta or 0:.2f} s, {ljud_s:.1f} s ljud på "
              f"{time.perf_counter() - t0:.2f} s: {text[:50]}", flush=True)

    def _json(self, b):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def main():
    global M
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8797)
    args = ap.parse_args()
    from voxcpm import VoxCPM
    t = time.time()
    M = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=True, device="cuda")
    kort_cache(M)
    for h in ["neutral", "glad"]:  # uppvärmning och kompilering
        for _ in tala("Hej, nu är jag igång och redo att prata.", h):
            pass
    print(f"Talserver (VoxCPM2): http://127.0.0.1:{args.port}, redo på {time.time() - t:.0f} s", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
