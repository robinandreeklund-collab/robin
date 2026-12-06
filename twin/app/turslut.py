"""Turslut från ljudet: Smart Turn hör på tonfallet om någon är klar eller bara tar en paus
(research/som-en-riktig-manniska-2026-12-05.md, A1; research/stacken-under-huven-2026-12-06.md, steg 3).

- Engelska och tyska: Smart Turn v3.2 (Pipecat/Daily, BSD-2, ~8 MB ONNX, Whisper-tiny-kodare).
- Svenska: egen Smart Turn (twin/turslut_sv/trana.py): samma modell, men kodaren från KB-Whisper tiny och tränad på
  svenska (v3.2 tog avklippta svenska meningar för färdiga turer). Finns den inte gäller tystnadsgränserna i lyssna.py.

Modellerna: brain/data/modeller/smart-turn/ (gitignorerad). Indata som i Pipecats inference.py: de sista 8 s ljud i
16 kHz, normaliserat, Whisper-mel med 80 band och 800 bildrutor."""
import threading
import time
from pathlib import Path

import numpy as np

KATALOG = Path(__file__).resolve().parents[2] / "brain" / "data" / "modeller" / "smart-turn"
MODELLER = {"en": KATALOG / "smart-turn-v3.2-cpu.onnx", "de": KATALOG / "smart-turn-v3.2-cpu.onnx",
            "sv": KATALOG / "smart-turn-sv.onnx"}
MODELL = MODELLER["en"]  # (bakåtkompatibelt namn)
SR = 16000
N = 8 * SR
_las = threading.Lock()
_sess: dict = {}
_fe = None


def finns(sprak: str = "en") -> bool:
    return sprak in MODELLER and MODELLER[sprak].exists()


def _ladda(sprak: str):
    global _fe
    fil = MODELLER[sprak]
    if fil not in _sess:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = 2, 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _sess[fil] = ort.InferenceSession(str(fil), o, providers=["CPUExecutionProvider"])
    if _fe is None:
        from faster_whisper.feature_extractor import FeatureExtractor
        _fe = FeatureExtractor(feature_size=80, sampling_rate=SR, chunk_length=8)
    return _sess[fil]


def sannolikhet(a16: np.ndarray, sprak: str = "en") -> tuple[float, float]:
    """(sannolikhet att turen är slut, ms). a16: hela yttrandet hittills, float32 16 kHz."""
    t = time.perf_counter()
    with _las:
        sess = _ladda(sprak)
        a = np.asarray(a16[-N:], dtype=np.float32)
        a = (a - a.mean()) / np.sqrt(a.var() + 1e-7)  # do_normalize i Whispers egen extraktor
        if len(a) < N:
            a = np.concatenate([a, np.zeros(N - len(a), np.float32)])
        mel = _fe(a, padding=0)[:, :800]
        if mel.shape[1] < 800:
            mel = np.pad(mel, ((0, 0), (0, 800 - mel.shape[1])), constant_values=float(mel.min()))
        ut = float(sess.run(None, {"input_features": mel[None].astype(np.float32)})[0][0][0])
    p = ut if 0.0 <= ut <= 1.0 else 1 / (1 + np.exp(-ut))  # utgången heter logits men är redan en sannolikhet (v3)
    return float(p), (time.perf_counter() - t) * 1000
