"""FITQ-hjärnan (Qwen 3.5 9B FITQ 5.0 bpw, TensorFold) i röstens och ansiktets process (egen konvertering 2026-12-09).

TensorFold byggt som DLL (tensorfold.dll, tf_main = samma server som tensorfold-native.exe) laddas med ctypes och kör
OpenAI-servern på 127.0.0.1:1234 (robin-hjarna) i en tråd här. Då delar hjärnan CUDA-kontext med röst och ansikte:
kärnorna körs samtidigt på kortet och röstens och ansiktets strömmar (prioritet -1) går före hjärnans (0), i stället för
att Windows tidsdelar kortet mellan processer. Bygget ligger utanför repot: %LOCALAPPDATA%\\Tvillingen\\fitq.
"""
import ctypes
import os
import threading
import time
import urllib.request

B = os.environ.get("TWIN_FITQ_DIR", os.path.join(os.environ["LOCALAPPDATA"], "Tvillingen", "fitq"))
INST = os.environ.get("TWIN_FITQ_INST") or "inst-1.4.2"  # "inst" = den förra motorn (1.3.10), som i brain/hjarnan.ps1
BIN = os.path.join(B, INST, "native", "bin")
PORT = 1234
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64"

# Samma inställningar som brain/hjarnan.ps1 -Motor fitq (Qwen 3.5-familjen har bf16/fp8-cache, inte int8)
ARG = ["tensorfold-native", "serve", os.path.join(B, "modeller", "qwen3_5_9b"), "--name", "robin-hjarna",
       "--host", "127.0.0.1", "--port", str(PORT), "--context", "12288", "--parallel", os.environ.get("TWIN_FITQ_PLATSER", "1"), "--max-tokens", "4096",
       "--no-thinking", "--temperature", "0.7", "--top-p", "0.95", "--top-k", "20",
       "--prompt-cache-gib", "6", "--spill-gib", "0", "--drafter", os.path.join(B, "modeller", "qwen3_5_9b", "mtp"),
       "--embedding-residency", "host"] + (["--vision"] if os.environ.get("TWIN_FITQ_SYN", "1") != "0" else [])
MILJO = {"TENSORFOLD_MEMORY_RESERVE_GIB": "1",
         # cachen sparar vid varje meddelandes början: hela systemprompten återanvänds (se brain/hjarnan.ps1)
         "TF_QWEN_REQUEST_STARTS": "1", "TF_CUT_REPLY": "0", "TF_CUT_MIN": "256", "TF_MTP_DRAFTS": "1",
         # kamerans JPEG avkodas med libjpeg-turbo (installerat i %LOCALAPPDATA%\Tvillingen\libjpeg-turbo)
         "TENSORFOLD_LIBTURBOJPEG": os.path.join(os.environ["LOCALAPPDATA"], "Tvillingen", "libjpeg-turbo", "bin", "turbojpeg.dll"),
         "CUDA_CACHE_PATH": os.path.join(B, "cache", "nv"), "XDG_CACHE_HOME": os.path.join(B, "cache"),
         "TENSORFOLD_ROOT": os.path.join(B, INST, "native")}
if os.environ.get("TWIN_FORLAS") == "1":  # läget före </bakgrund sparas (brain/robin_brain/forlas.py), som i hjarnan.ps1
    MILJO["TF_CUT_TEXT"] = "</bakgrund"
    MILJO.update(TENSORFOLD_PREFILL_POLICY="fcfs", TENSORFOLD_PREFILL_TOKENS="256")  # korta steg, som i hjarnan.ps1
# Bara under starten: med XDG_CACHE_HOME kvar hittar rösten inte VoxCPM2 i HF-cachen
BARA_START = ("XDG_CACHE_HOME",)


def _halsa() -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
        return True
    except Exception:  # noqa: BLE001
        return False


def starta(vanta_s: float = 600) -> threading.Thread:
    """Startar hjärnan i en daemontråd och väntar tills den svarar. Kastar RuntimeError om den inte kommer upp."""
    if _halsa():
        raise RuntimeError(f"port {PORT} är redan upptagen (kör llama-server/tensorfold-native redan?)")
    for k, v in MILJO.items():
        os.environ[k] = v
    os.add_dll_directory(BIN)
    # synens torn (--vision) laddar cublasLt64_13.dll via PATH
    if os.path.isdir(CUDA_BIN) and CUDA_BIN not in os.environ.get("PATH", ""):
        os.environ["PATH"] = CUDA_BIN + os.pathsep + os.environ.get("PATH", "")
    dll = ctypes.CDLL(os.path.join(BIN, "tensorfold.dll"))
    dll.tf_main.argtypes = [ctypes.c_wchar_p]
    dll.tf_main.restype = ctypes.c_int
    rad = " ".join(f'"{x}"' if " " in x else x for x in ARG)
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("rc", dll.tf_main(rad)), daemon=True, name="fitq-hjarna")
    t0 = time.time()
    t.start()
    while time.time() - t0 < vanta_s and t.is_alive() and not _halsa():
        time.sleep(1)
    for k in BARA_START:
        os.environ.pop(k, None)
    if not _halsa():
        raise RuntimeError(f"FITQ-hjärnan startade inte (tf_main {res.get('rc')})")
    print(f"FITQ-hjärnan (samma process) redo på http://127.0.0.1:{PORT} efter {time.time() - t0:.0f} s", flush=True)
    return t
