"""Ansiktsserver med Avatar Forcing (af_motor.py) och v4-bilden. Samma gränssnitt som Ditto-servern
(twin/ditto/ditto_server.py), så att appen byter med TWIN_FACE_URL=http://127.0.0.1:8794.

  .venv\\Scripts\\python.exe af_server.py [--port 8794] [--bild private\\robin_v4.jpg] [--nfe 10]

  GET  /info, /idle.mp4
  POST /stream?sid=&state=&final=&w=&q=     talet: PCM16 24 kHz i bitar -> JPEG-bilder (block om 10)
  POST /lyssna?sid=&state=&final=&w=&q=     lyssnarläget: användarens ljud (PCM16 24 kHz); kamerabilder med
                                            Content-Type image/jpeg -> användarens rörelse
Svaren: [antal][längd][jpeg]... med X-State/X-Resume (tomgångsbilden att fortsätta på efter final).
"""
import argparse
import json
import queue
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402

# även ett svar utan levande ström ritar sitt första block på 0,44 s ljud (i st f 0,68), som den levande gör sedan del 2
FORSTA_ALLA = __import__("os").environ.get("AF_FORSTA_ALLA", "0") == "1"
JPEG_W, JPEG_Q = am.HEL_STORLEK, 88  # samma bredd som motorn ritar (AF_STORLEK)
M: "am.Motor | None" = None
SESS: dict[str, "am.Session"] = {}
IDLE_MP4 = HERE / "private" / "af_idle.mp4"

# Allt grafikkortsarbete i en tråd (cuDNN/minne per tråd; samma lärdom som Ditto- och MuseTalk-servrarna)
_JOBS: queue.Queue = queue.Queue()
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
_JPEG = ThreadPoolExecutor(8)  # cv2 släpper GIL under kodningen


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


def koda_tomgang(frames):
    import subprocess
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", "25", "-i", "pipe:0", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-g", "5",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(IDLE_MP4)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


class H(BaseHTTPRequestHandler):
    # Öppna anslutningar: appen anropar en gång per block (0,4 s) och per lyssnarbit. En ny anslutning per anrop
    # kostade 0,7 ms i median och ~16 ms i vart tjugonde anrop på Windows (2026-12-07). Alla svar har Content-Length.
    protocol_version = "HTTP/1.1"
    timeout = 120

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
            return self._send(200, IDLE_MP4.read_bytes(), "video/mp4")
        if p == "/info":
            body = {"frames": len(M.idle_frames), "fps": am.FPS, "gestures": sorted(am.GESTER_AF) if M.rk is not None else [], "lyssna": {}, "motor": "avatarforcing",
                    "lyssnarstrom": True}
            import torch  # grafikminnet i processen (röst och ansikte delar den i tvilling_gpu.py), F21
            body["minne_gb"] = {"nu": round(torch.cuda.memory_allocated() / 2**30, 2),
                                "mest": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                "reserverat": round(torch.cuda.memory_reserved() / 2**30, 2)}
            return self._send(200, json.dumps(body).encode(), "application/json")
        self._send(404, b"", "text/plain")

    def _state(self, q):
        raw = q.get("state", ["0"])[0]
        return json.loads(raw).get("c", 0) if raw.startswith("{") else int(raw)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if u.path not in ("/stream", "/lyssna"):
            return self._send(404, b"", "text/plain")
        lyssna = u.path == "/lyssna"
        sid, final = q["sid"][0], q.get("final", ["0"])[0] == "1"
        w = int(q["w"][0]) if q.get("w") else JPEG_W
        qual = int(q["q"][0]) if q.get("q") else JPEG_Q
        bild = self.headers.get("Content-Type", "").startswith("image/")
        t0 = time.perf_counter()

        lev = q.get("lev", ["0"])[0] == "1"  # levande session: samma ström för lyssnande, tänkande och tal

        fran = {"k": None}

        def job():
            s = SESS.get(sid)
            if s is None:
                s = SESS[sid] = am.Session(M, self._state(q))
            s.t = time.time()
            s.ut_w = w  # motorn ritar direkt i den bredd som skickas
            if bild:  # kamerabild: användarens ansikte -> rörelsen för bildrutorna som kommer
                s.lagg_kamera(body)
                return s, [], None, s.k
            if lyssna and s.lage == "tal" and not final:  # talet pågår i samma ström: lyssnandet ritar inget
                return s, [], None, s.k
            k0 = s.k
            if lev and not lyssna and s.lage != "tal" and q.get("visas"):  # talet får börja i bilden som syns
                s.k_visas = int(q["visas"][0])
            if not lyssna and (lev or FORSTA_ALLA) and s.lage != "tal":  # första talbitarna: samlas tills första blocket kan ritas
                if not s.vanta_tal(body, final, q.get("add", [])):
                    return s, [], None, s.k
                body_ = b""
            else:
                body_ = body
            for g in ([] if body_ is not body else q.get("add", [])):  # gest från hjärnan (verktyget rorelse): läggs på rörelsen, inget klippbyte
                if g.startswith("repris:"):  # Robins riktiga rörelse, från bilden där den här bitens ljud börjar
                    ok = s.lagg_repris(g[7:], len(s.avatar) // am.HOP)
                    print(f"repris {sid[:6]}: {g[7:]} {'vid bild ' + str(len(s.avatar) // am.HOP) if ok else 'finns inte'} (ritar bild {s.k})", flush=True)
                elif not s.lagg_gest(g):
                    print("okänd gest:", g, flush=True)
                else:
                    print(f"gest {sid[:6]}: {g} vid bild {s.k}", flush=True)
            s.lagg_ljud(body_, "user" if lyssna else "avatar")
            hel = lev and not lyssna
            frames = s.step(final, lyssna=lyssna, hel=hel)
            if frames and not lyssna:
                fran["k"], s.k_fran = getattr(s, "k_fran", None), None
            resume = None
            if final and hel:  # svaret är slut men samtalet fortsätter: tillbaka till lyssnande, direkt
                s.till_lyssna(lead_s=0.6)
                frames += s.step(False, lyssna=True)
            elif final:
                tail, resume = s.avsluta()
                frames += tail
            mel = s.__dict__.pop("mellan_ut", [])  # AF_MELLAN: en mellanbild före varje bild
            fran["mellan"] = mel if len(mel) == len(frames) else []
            return s, frames, resume, k0
        try:
            s, frames, resume, k0 = gpu_run(job)
        except Exception as ex:  # t.ex. minnet: svara tomt i stället för att hänga, och logga
            print(f"fel i {u.path}: {type(ex).__name__}: {ex}", flush=True)
            SESS.pop(sid, None)
            return self._send(500, b"", "text/plain")
        fore = len(SESS)
        if final and not (lev and not lyssna):
            SESS.pop(sid, None)
        for k in [k for k, v in SESS.items() if time.time() - v.t > 300]:
            SESS.pop(k, None)
        if len(SESS) < fore:  # sessionernas KV-minne är fritt: lämna tillbaka det till kortet, som delas med hjärnan och
            import torch      # rösten (annars växte servern 4,2 -> 5,4 GB och tryckte ut dem i delat minne: osynkat)
            gpu_run(torch.cuda.empty_cache)
        _tj = time.perf_counter()
        mel = fran.get("mellan") or []
        jpgs = list(_JPEG.map(lambda f: jpg(f, w, qual), frames + mel))  # parallellt: 22 ms -> 3 ms per block
        jpgs, mjpgs = jpgs[:len(frames)], jpgs[len(frames):]
        if am.TID and jpgs:
            am._TIDER.setdefault("srv:jpeg", []).append((time.perf_counter() - _tj) * 1000)
            am._TIDER.setdefault("srv:allt", []).append((time.perf_counter() - t0) * 1000)
        if jpgs:
            print(f"{'lyssna' if lyssna else 'ström'} {sid[:6]}: {len(jpgs)} bilder på {time.perf_counter() - t0:.2f} s",
                  flush=True)
        data = struct.pack("<I", len(jpgs)) + b"".join(struct.pack("<I", len(j)) + j for j in jpgs)
        # mellanbilderna efter bilderna, i samma form: den som inte läser X-Mellan ser bara de vanliga bildernas del
        data += b"".join(struct.pack("<I", len(j)) + j for j in mjpgs)
        r = resume if resume is not None else 0
        return self._send(200, data, "application/octet-stream",
                          {"X-State": json.dumps({"c": r}), "X-Resume": str(r), "X-Frames": str(len(jpgs)),
                           "X-K": str(k0), "X-Lage": s.lage or "", **({"X-Mellan": str(len(mjpgs))} if mjpgs else {}), **({"X-K-Fran": str(fran["k"])} if fran["k"] is not None else {}),
                           # serverns egen tid (kö till grafikkortet + ritning + JPEG): appen räknar hoppets kostnad
                           "X-Srv-Ms": f"{(time.perf_counter() - t0) * 1000:.1f}"})


def main():
    global M
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8794)
    ap.add_argument("--bild", default=str(HERE / "private" / ("robin_v5.jpg" if (HERE / "private" / "robin_v5.jpg").exists() else "robin_v4.jpg")))  # v5: samma bild i 1500x2000
    ap.add_argument("--nfe", type=int, default=10)
    # 2,5: läppslut vid m/b/p 67 % mot 51 % med 2,0 och 59 % med 3,0, och ögat ser ingen överdrift (lappsynk-provet 2026-12-06)
    ap.add_argument("--acfg", type=float, default=2.5, help="ljudstyrkan (classifier-free guidance för ljudet)")
    ap.add_argument("--minne", type=float, default=4.5, help="tak för grafikminnet i GB")
    a = ap.parse_args()
    threading.Thread(target=_gpu_worker, daemon=True).start()
    # Grafikkortet delas med språkmodellen (LM Studio), rösten och hörseln: utan tak höll PyTorch 13,7 GB i reserv
    # och allt blev långsamt (minnet fullt). Med tak frigör den reserven själv.
    import torch
    torch.cuda.set_per_process_memory_fraction(a.minne / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    M = gpu_run(lambda: am.Motor(str(Path(a.bild).resolve()), nfe=a.nfe, a_cfg=a.acfg))
    print(f"ljudstyrka (a_cfg) {a.acfg}", flush=True)
    if am.GRAF:
        gpu_run(M.forvarm)
    print(f"grafikminne: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB som mest, "
          f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserverat", flush=True)
    koda_tomgang(M.idle_frames)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"Avatar Forcing-ansiktsserver: http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
