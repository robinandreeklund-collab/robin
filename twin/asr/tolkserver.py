"""KB-Whisper som strömmande taltolk över HTTP (8796), i röstens och ansiktets process (twin/gpu/tvilling_gpu.py).

  POST /tolka?sid=   PCM16 16 kHz mono, hela yttrandet hittills -> {"text", "ms", "steg"}; förra passets text per sid är utkastet
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

M = None
UTKAST: dict[str, tuple[float, list[int]]] = {}
KOR = lambda f: f()  # tvilling_gpu.py lägger taltolkens egen CUDA-ström runt anropet


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120
    disable_nagle_algorithm = True

    def log_message(self, *a):
        pass

    def _json(self, d, kod=200):
        b = json.dumps(d, ensure_ascii=False).encode("utf-8")
        self.send_response(kod)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._json({"redo": M is not None})

    def do_POST(self):
        t0 = time.perf_counter()
        sid = parse_qs(urlparse(self.path).query).get("sid", [""])[0]
        a = np.frombuffer(self.rfile.read(int(self.headers.get("Content-Length", 0))), "<i2").astype(np.float32) / 32768
        try:
            nu = time.time()
            for k in [k for k, (t, _) in list(UTKAST.items()) if nu - t > 60]:
                UTKAST.pop(k, None)
            ids = KOR(lambda: M.tolka(a, UTKAST.get(sid, (0, []))[1]))
            if sid:
                UTKAST[sid] = (nu, ids)
            self._json({"text": M.text(ids), "ms": round((time.perf_counter() - t0) * 1000, 1), "steg": M.tid["steg"]})
        except Exception as e:  # noqa: BLE001 - appen faller tillbaka på faster-whisper
            print("taltolken:", type(e).__name__, e, flush=True)
            self._json({"fel": str(e)}, 500)


def starta(vokabular: str, port: int = 8796, kor=None):
    global M, KOR
    from kb_strom import NAMN, KBStrom
    KOR = kor or KOR
    M = KOR(lambda: KBStrom(vokabular, NAMN))
    for n in (16000, 48000):
        KOR(lambda: M.tolka(np.zeros(n, np.float32)))
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever, daemon=True, name="taltolk").start()
    print(f"Taltolk (KB-Whisper, strömmande): http://127.0.0.1:{port}", flush=True)
