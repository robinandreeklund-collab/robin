"""Turslut från ljudet: Smart Turn v3 (Pipecat/Daily, BSD-2, ~8 MB ONNX, Whisper-tiny-kodare) hör på tonfallet om
någon är klar eller bara tar en paus (research/som-en-riktig-manniska-2026-12-05.md, A1). Svenska finns inte bland
modellens språk, så den används för engelska och tyska; svenska behåller tystnadsgränserna i lyssna.py.

Modellen: brain/data/modeller/smart-turn/smart-turn-v3.2-cpu.onnx (gitignorerad). Indata som i Pipecats
inference.py: de sista 8 s ljud i 16 kHz, normaliserat, Whisper-mel med 80 band och 800 bildrutor."""
import threading
import time
from pathlib import Path

import numpy as np

MODELL = Path(__file__).resolve().parents[2] / "brain" / "data" / "modeller" / "smart-turn" / "smart-turn-v3.2-cpu.onnx"
SR = 16000
N = 8 * SR
_las = threading.Lock()
_sess = None
_fe = None


def finns() -> bool:
    return MODELL.exists()


def _ladda():
    global _sess, _fe
    if _sess is None:
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = 2, 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _sess = ort.InferenceSession(str(MODELL), o, providers=["CPUExecutionProvider"])
        _fe = FeatureExtractor(feature_size=80, sampling_rate=SR, chunk_length=8)


def sannolikhet(a16: np.ndarray) -> tuple[float, float]:
    """(sannolikhet att turen är slut, ms). a16: hela yttrandet hittills, float32 16 kHz."""
    t = time.perf_counter()
    with _las:
        _ladda()
        a = np.asarray(a16[-N:], dtype=np.float32)
        a = (a - a.mean()) / np.sqrt(a.var() + 1e-7)  # do_normalize i Whispers egen extraktor
        if len(a) < N:
            a = np.concatenate([a, np.zeros(N - len(a), np.float32)])
        mel = _fe(a, padding=0)[:, :800]
        if mel.shape[1] < 800:
            mel = np.pad(mel, ((0, 0), (0, 800 - mel.shape[1])), constant_values=float(mel.min()))
        ut = float(_sess.run(None, {"input_features": mel[None].astype(np.float32)})[0][0][0])
    p = ut if 0.0 <= ut <= 1.0 else 1 / (1 + np.exp(-ut))  # utgången heter logits men är redan en sannolikhet (v3)
    return float(p), (time.perf_counter() - t) * 1000
