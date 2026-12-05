"""Cross-encoder-reranker för minnet: bge-reranker-v2-m3 (BAAI, flerspråkig) på GPU:n, som en liten lokal tjänst.
Hjärnans venv har inte torch, så tjänsten körs i röstens venv:
  twin\\voice\\.venv\\Scripts\\python.exe brain\\reranker_server.py
POST /rerank {"fraga": "...", "texter": ["...", ...]} -> {"poang": [..], "ms": ..}   (127.0.0.1:8799)
Hjärnan (memory.rerank) anropar med kort timeout och faller tillbaka på ren bge-m3 om tjänsten inte svarar."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELL = os.environ.get("RERANKER_MODELL", "BAAI/bge-reranker-v2-m3")
PORT = int(os.environ.get("RERANKER_PORT", "8799"))
MAX_LEN = 320  # minnena är korta (högst ~400 tecken); kort längd håller VRAM nere bredvid LM Studio
# GPU som standard igen (2026-12-05): på CPU tog 10 riktiga kandidater 140-175 ms i varje svar, på GPU 22-30 ms.
# Förut (med Qwen 27B) spillde språkmodellen då över i delat minne; med 9B toppar grafikminnet på ~31,3 av 32,6 GB
# och rösten och ansiktet höll realtid utan ett glapp (generalrepetitionen). RERANKER_ENHET=cpu om det blir trångt.
DEV = os.environ.get("RERANKER_ENHET", "cuda")
if DEV == "cuda" and not torch.cuda.is_available():
    DEV = "cpu"

tok = AutoTokenizer.from_pretrained(MODELL)
model = AutoModelForSequenceClassification.from_pretrained(
    MODELL, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16).to(DEV).eval()
LAS = threading.Lock()  # en GPU-körning i taget


@torch.inference_mode()
def poang(fraga: str, texter: list[str]) -> list[float]:
    if not texter:
        return []
    with LAS:
        enc = tok([[fraga, t] for t in texter], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(DEV)
        return model(**enc).logits.view(-1).float().cpu().tolist()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _svar(self, kod: int, obj: dict):
        b = json.dumps(obj).encode()
        self.send_response(kod)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._svar(200, {"modell": MODELL, "enhet": DEV})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "replace"))
            t = time.perf_counter()
            p = poang(str(req.get("fraga", "")), [str(x) for x in req.get("texter", [])][:64])
            self._svar(200, {"poang": p, "ms": round(1000 * (time.perf_counter() - t), 1)})
        except Exception as ex:  # noqa: BLE001
            self._svar(500, {"fel": str(ex)})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    poang("värm upp", ["en mening"] * 4)
    print(f"reranker: {MODELL} på {DEV}, http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
