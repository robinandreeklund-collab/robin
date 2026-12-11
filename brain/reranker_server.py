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

from pathlib import Path

# Finjusterade på Robins egna minnen (minnessok/finjustera.py, 2026-12-05) när de finns, annars grundmodellerna.
# Vikterna ligger i data/modeller/ (gitignorerad): de innehåller familjens minnen.
_MOD = Path(__file__).resolve().parent / "data" / "modeller"
MODELL = os.environ.get("RERANKER_MODELL", str(_MOD / "reranker-robin") if (_MOD / "reranker-robin").exists()
                        else "BAAI/bge-reranker-v2-m3")
INB_MODELL = os.environ.get("INBADDNING_MODELL", str(_MOD / "bge-m3-robin") if (_MOD / "bge-m3-robin").exists() else "")
PORT = int(os.environ.get("RERANKER_PORT", "8799"))
MAX_LEN = 320  # minnena är korta (högst ~400 tecken); kort längd håller VRAM nere bredvid LM Studio
# GPU som standard igen (2026-12-05): på CPU tog 10 riktiga kandidater 140-175 ms i varje svar, på GPU 22-30 ms.
# Förut (med Qwen 27B) spillde språkmodellen då över i delat minne; med 9B toppar grafikminnet på ~31,3 av 32,6 GB
# och rösten och ansiktet höll realtid utan ett glapp (generalrepetitionen). RERANKER_ENHET=cpu om det blir trångt.
# Med 9B Q8_0 (2026-12-06) blev det trångt: 31 av 32,6 GB, och 0,43 GB av språkmodellen låg i delat minne, så
# hjärna och röst blev 2-3 gånger långsammare i Meet-repetitionen. start_tvillingen.ps1 kör därför rerankern på CPU
# (offentligt hämtas inga minnen alls; hemma kostar det ~150 ms). CUDA_VISIBLE_DEVICES='' i skriptet gjorde inget:
# PowerShell tar bort en variabel som sätts till tom sträng.
# Tillbaka på GPU (2026-12-06): med llama-server i stället för LM Studio finns plats (30,1 av 32,6 GB, inget i delat
# minne). 10 kandidater 9 ms och frågans inbäddning 10 ms; röst, ansikte och hjärna som förut (mat_gpu alla3).
# start_tvillingen.ps1 (2026-12-09): på kortet med 9B-hjärnan (standard), på CPU med FITQ-35B (hjärna, röst och
# ansikte behöver hela kortet, research/fitq-test-2026-12-08.md); TWIN_RERANKER_ENHET styr.
DEV = os.environ.get("RERANKER_ENHET", "cuda")
if DEV == "cuda" and not torch.cuda.is_available():
    DEV = "cpu"

tok = AutoTokenizer.from_pretrained(MODELL)
# Ordtabellen (250 002 x 1024, halva modellen) i vanligt minne, bara frågans rader på kortet (minne_latt.py): ~1 GB mindre
# grafikminne för de två modellerna, samma poäng och vektorer (2026-12-10: 355 testfrågor lika, samma tid). Vikterna i
# 8 bitar sparar 0,5 GB till men kostar 2-3 ms och ändrar ordningen i några svar: RERANKER_INT8=1.
from minne_latt import latta
LATT = DEV == "cuda" and os.environ.get("RERANKER_LATT", "1") == "1"
INT8 = os.environ.get("RERANKER_INT8") == "1"
model = AutoModelForSequenceClassification.from_pretrained(
    MODELL, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16)
model = latta(model, DEV, int8=INT8) if LATT else model.to(DEV).eval()
LAS = threading.Lock()  # en GPU-körning i taget

# Inbäddningarna (bge-m3, finjusterad) i samma tjänst, med LM Studios/OpenAI:s gränssnitt (POST /v1/embeddings), så att
# hjärnan bara byter adress (config.EMBED_URL). minnessok/omindexera.py räknar om databasens vektorer med samma kodning.
inb = None
if INB_MODELL:
    from sentence_transformers import SentenceTransformer
    inb = SentenceTransformer(INB_MODELL, device="cpu" if LATT else DEV,
                              model_kwargs={"torch_dtype": torch.float16 if DEV == "cuda" else torch.bfloat16})
    if LATT:
        inb = latta(inb, DEV, int8=INT8)
    inb.max_seq_length = 512


@torch.inference_mode()
def koda(texter: list[str]) -> list[list[float]]:
    with LAS:
        return inb.encode(texter, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
                          show_progress_bar=False).astype("float32").tolist()


@torch.inference_mode()
def poang(fraga: str, texter: list[str]) -> list[float]:
    if not texter:
        return []
    with LAS:
        enc = tok([[fraga, t] for t in texter], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(DEV)
        return model(**enc).logits.view(-1).float().cpu().tolist()


class Handler(BaseHTTPRequestHandler):
    # Anslutningen hålls öppen mellan anropen (hjärnan och OpenAI-klienten återanvänder den): en ny anslutning per anrop
    # kostade 15 ms i Windows (2026-12-10). Alla svar har Content-Length (_svar).
    protocol_version = "HTTP/1.1"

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
        self._svar(200, {"modell": MODELL, "inbaddning": INB_MODELL, "enhet": DEV})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "replace"))
            t = time.perf_counter()
            if self.path.rstrip("/").endswith("/embeddings"):
                if inb is None:
                    return self._svar(404, {"fel": "ingen inbäddningsmodell"})
                inp = req.get("input", [])
                inp = [inp] if isinstance(inp, str) else [str(x) for x in inp]
                return self._svar(200, {"object": "list", "model": "bge-m3-robin",
                                        "data": [{"object": "embedding", "index": i, "embedding": v}
                                                 for i, v in enumerate(koda(inp))]})
            p = poang(str(req.get("fraga", "")), [str(x) for x in req.get("texter", [])][:64])
            self._svar(200, {"poang": p, "ms": round(1000 * (time.perf_counter() - t), 1)})
        except Exception as ex:  # noqa: BLE001
            self._svar(500, {"fel": str(ex)})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    poang("värm upp", ["en mening"] * 4)
    if inb is not None:
        koda(["värm upp"])
    print(f"minnestjänsten: reranker {MODELL}, inbäddning {INB_MODELL or '(ingen)'} på {DEV}, http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
