"""Tränar en svensk Smart Turn (research/stacken-under-huven-2026-12-06.md, steg 3).

Samma modell som Pipecats Smart Turn v3 (BSD-2: Whisper-tinys kodare över 8 s ljud, uppmärksamhetspoolning och en
liten klassificerare, sannolikhet att turen är slut), men kodaren börjar från KB-Whisper tiny (redan tränad på
svenska) och datan är svensk (syntes.py) plus en del av Pipecats öppna data på 23 språk (bl.a. norska och danska).

Mel-spektrogrammet görs exakt som i twin/app/turslut.py (faster-whispers FeatureExtractor, 80 band, 800 bildrutor),
så att träning och körning ser samma indata.

Test: (1) svenska syntetiska prov utanför träningen, (2) Pipecats prov utanför träningen, (3) Robins riktiga turer ur
intervjuläget (twin/voice/samtal, aldrig i träningen): hela turen = klar, avklippt vid en ordgräns = inte klar.
Dagens Smart Turn v3.2 körs på samma test som jämförelse.

Ut: twin/private/turslut_sv/modell/ (bästa vikterna, ONNX) och resultat.json.

  twin/gpu/.venv/Scripts/python.exe twin/turslut_sv/trana.py [--epoker 4]
"""
import argparse
import glob
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

TWIN = Path(__file__).resolve().parents[1]
DATA = TWIN / "private" / "turslut_sv"
UPSTREAM = Path(os.environ["LOCALAPPDATA"]) / "Tvillingen" / "smart-turn-upstream" / "data" / "data"
V32 = TWIN.parent / "brain" / "data" / "modeller" / "smart-turn" / "smart-turn-v3.2-cpu.onnx"
SR = 16000
N = 8 * SR


# ---------------- modellen (som Pipecats SmartTurnV3Model) ----------------
class SmartTurn(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.encoder = enc
        h = enc.config.d_model
        self.pool_attention = nn.Sequential(nn.Linear(h, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = nn.Sequential(nn.Linear(h, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
                                        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        for m in [*self.pool_attention, *self.classifier]:
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0.0, 0.1)
                m.bias.data.zero_()

    def forward(self, mel):  # (B, 80, 800) -> logit (B,)
        h = self.encoder(input_features=mel).last_hidden_state
        a = torch.softmax(self.pool_attention(h), dim=1)
        return self.classifier((h * a).sum(1)).squeeze(-1)


def bygg_modell():
    from huggingface_hub import snapshot_download
    from transformers import WhisperConfig, WhisperModel
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    p = snapshot_download("KBLab/kb-whisper-tiny", local_files_only=True)
    full = WhisperModel.from_pretrained(p)
    cfg = WhisperConfig.from_pretrained(p)
    cfg.max_source_positions = 400  # 8 s = 800 mel-rutor = 400 positioner (upstream)
    enc = WhisperEncoder(cfg)
    sd = full.encoder.state_dict()
    sd["embed_positions.weight"] = sd["embed_positions.weight"][:400]
    enc.load_state_dict(sd)
    return SmartTurn(enc)


# ---------------- indata (som turslut.py) ----------------
_FE = None


def mel(a: np.ndarray) -> np.ndarray:
    global _FE
    if _FE is None:
        from faster_whisper.feature_extractor import FeatureExtractor
        _FE = FeatureExtractor(feature_size=80, sampling_rate=SR, chunk_length=8)
    a = np.asarray(a[-N:], dtype=np.float32)
    a = (a - a.mean()) / np.sqrt(a.var() + 1e-7)
    if len(a) < N:
        a = np.concatenate([a, np.zeros(N - len(a), np.float32)])
    m = _FE(a, padding=0)[:, :800]
    if m.shape[1] < 800:
        m = np.pad(m, ((0, 0), (0, 800 - m.shape[1])), constant_values=float(m.min()))
    return m.astype(np.float32)


def forstark(a: np.ndarray, rng: np.random.Generator, svans: bool) -> np.ndarray:
    """Tystnad efter turen (appen frågar efter 200+ ms tystnad), brus och volym."""
    a = a.astype(np.float32) * rng.uniform(0.3, 1.5)
    if svans:
        a = np.concatenate([a, np.zeros(int(rng.uniform(0.1, 0.5) * SR), np.float32)])
    if rng.random() < 0.6:
        p = np.sqrt((a ** 2).mean() + 1e-9)
        a = a + rng.standard_normal(len(a)).astype(np.float32) * p / (10 ** (rng.uniform(15, 45) / 20))
    return a


class Prov(torch.utils.data.Dataset):
    def __init__(self, rader, aug: bool):
        self.rader, self.aug = rader, aug

    def __len__(self):
        return len(self.rader)

    def __getitem__(self, i):
        r = self.rader[i]
        a = r["ljud"]() if callable(r["ljud"]) else r["ljud"]
        rng = np.random.default_rng(None if self.aug else i)
        a = forstark(a, rng, r["svans"]) if self.aug else (
            np.concatenate([a, np.zeros(int(0.25 * SR), np.float32)]) if r["svans"] else a)
        return torch.from_numpy(mel(a)), torch.tensor(float(r["etikett"]))


def las_wav(p):
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    if sr != SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    return w


def svenska():
    rader = [json.loads(r) for r in open(DATA / "prov.jsonl", encoding="utf-8")]
    ut = {"train": [], "val": []}
    for r in rader:
        ut[r["del"]].append({"ljud": las_wav(DATA / "ljud" / r["fil"]), "etikett": r["etikett"], "svans": True,
                             "kalla": f"sv_{r['typ']}"})
    return ut["train"], ut["val"]


def upstream(antal_test=600):
    import pyarrow.parquet as pq
    rader = []
    for f in sorted(glob.glob(str(UPSTREAM / "*.parquet"))):
        t = pq.read_table(f, columns=["audio", "language", "endpoint_bool"]).to_pydict()
        for au, sp, e in zip(t["audio"], t["language"], t["endpoint_bool"]):
            w, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(1)
            if sr != SR:
                import librosa
                w = librosa.resample(w, orig_sr=sr, target_sr=SR)
            rader.append({"ljud": w[-N:], "etikett": int(e), "svans": False, "kalla": f"up_{sp}"})
    random.Random(0).shuffle(rader)
    return rader[antal_test:], rader[:antal_test]


def robin_test(dagar=None, alla_kap=False):
    """Robins riktiga turer (intervjuläget): hela = klar, avklippt vid en ordgräns mitt i = inte klar. Ordgränserna
    räknas en gång och sparas (twin/private/turslut_sv/robin.json)."""
    cache = DATA / "robin.json"
    alla = sorted(glob.glob(str(TWIN / "voice" / "samtal" / "*" / "*.wav")))
    filer = [f for f in alla if dagar is None or Path(f).parent.name in dagar]
    if not cache.exists():
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download
        asr = WhisperModel(snapshot_download("KBLab/kb-whisper-large", allow_patterns=[
            "config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.json"],
            local_files_only=True), device="cuda", compute_type="int8_float16")
        g = {}
        for f in alla:
            w = las_wav(f)
            segs, _ = asr.transcribe(w, language="sv", beam_size=1, word_timestamps=True, vad_filter=False)
            ord_ = [o for s in segs for o in (s.words or [])]
            g[f] = [o.end for o in ord_[:-1] if not re.search(r"[.!?]$", o.word.strip()) and 0.3 < o.end < len(w) / SR - 0.4]
        cache.write_text(json.dumps(g), encoding="utf-8")
        del asr
    g = json.loads(cache.read_text(encoding="utf-8"))
    rng = random.Random(1)
    rader = []
    for f in filer:
        w = las_wav(f)
        # talets slut relativt filens egen nivå (inspelningarna ligger kring 0,015 RMS: en fast gräns på 0,02 hittade
        # inget tal i var femte fil och klippte bort slutet av talet i resten, så även "hela" turer lät avbrutna)
        r = np.sqrt(np.convolve(w ** 2, np.ones(160) / 160, "same"))
        e = np.flatnonzero(r > 0.12 * np.percentile(r, 95))
        w = w[: min(len(w), e[-1] + 1 + int(0.05 * SR))] if len(e) else w
        rader.append({"ljud": w, "etikett": 1, "svans": True, "kalla": "robin_hel"})
        gr = g.get(f) or []
        for t in rng.sample(gr, min(3 if alla_kap else 1, len(gr))):  # träning: upp till tre klipp per tur
            s = int(t * SR) + int(0.03 * SR)
            rader.append({"ljud": w[:s], "etikett": 0, "svans": True, "kalla": "robin_kap"})
    return rader


# ---------------- mätning ----------------
def matt(p: np.ndarray, y: np.ndarray, troskel: float = 0.5) -> dict:
    pred = p >= troskel
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {"n": len(y), "trafs": round((tp + tn) / max(1, len(y)), 4),
            "klar_hittad": round(tp / max(1, int((y == 1).sum())), 4),          # recall på klara turer
            "falskt_slut": round(1 - tn / max(1, int((y == 0).sum())), 4)}      # avbryter mitt i (det farliga)


def kor(model, rader, bs=64):
    dl = torch.utils.data.DataLoader(Prov(rader, False), batch_size=bs, num_workers=0)
    ps = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in dl:
            ps.append(torch.sigmoid(model(x.cuda()).float()).cpu().numpy())
    model.train()
    return np.concatenate(ps)


def kor_v32(rader):
    import onnxruntime as ort
    s = ort.InferenceSession(str(V32), providers=["CPUExecutionProvider"])
    ps = []
    for i in range(len(rader)):
        x, _ = Prov(rader, False)[i]
        u = float(s.run(None, {"input_features": x.numpy()[None]})[0][0][0])
        ps.append(u if 0 <= u <= 1 else 1 / (1 + math.exp(-u)))
    return np.array(ps)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoker", type=float, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--sv-vikt", type=int, default=2, help="svenska prov upprepas så många gånger per epok")
    ap.add_argument("--robin-dagar", default="2026-11-30,2026-12-02",
                    help="dagar ur intervjuläget som får tränas på (resten är test); tomt = inga")
    ap.add_argument("--robin-vikt", type=int, default=8)
    a = ap.parse_args()
    ut = DATA / "modell"
    ut.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sv_tr, sv_val = svenska()
    up_tr, up_test = upstream()
    rd = set(filter(None, a.robin_dagar.split(",")))
    alla_dagar = {Path(f).parent.name for f in glob.glob(str(TWIN / "voice" / "samtal" / "*" / "*.wav"))}
    rob = robin_test(alla_dagar - rd)
    rob_tr = robin_test(rd, alla_kap=True) if rd else []
    print(f"data: svenska {len(sv_tr)}+{len(sv_val)}, Pipecat {len(up_tr)}+{len(up_test)}, Robin {len(rob)} "
          f"({time.time() - t0:.0f} s)", flush=True)
    test = {"svenska_syntes": sv_val, "pipecat": up_test, "robin_riktig": rob}
    resultat = {"v3.2": {}}
    for k, r in test.items():
        y = np.array([x["etikett"] for x in r])
        resultat["v3.2"][k] = matt(kor_v32(r), y)
    print("Smart Turn v3.2 (idag):", json.dumps(resultat["v3.2"], ensure_ascii=False), flush=True)

    model = bygg_modell().cuda()
    train = up_tr + sv_tr * a.sv_vikt + rob_tr * a.robin_vikt
    print(f"Robin: {len(rob_tr)} träningsprov ({sorted(rd)}), {len(rob)} test", flush=True)
    dl = torch.utils.data.DataLoader(Prov(train, True), batch_size=a.batch, shuffle=True, num_workers=4,
                                     persistent_workers=True, drop_last=True)
    steg_tot = int(len(dl) * a.epoker)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    varm = int(0.1 * steg_tot)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / varm) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / steg_tot))))
    bast, steg = -1.0, 0
    print(f"{steg_tot} steg, batch {a.batch}", flush=True)
    while steg < steg_tot:
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x).float()
            pw = ((y == 0).sum() / (y == 1).sum().clamp(min=1)).clamp(0.1, 10)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            steg += 1
            if steg % 100 == 0:
                print(f"steg {steg}/{steg_tot}: förlust {loss.item():.4f}, {time.time() - t0:.0f} s", flush=True)
            if steg % 400 == 0 or steg == steg_tot:
                r = {k: matt(kor(model, v), np.array([z["etikett"] for z in v])) for k, v in test.items()
                     if k != "robin_riktig"}
                poang = r["svenska_syntes"]["trafs"] + 0.5 * r["pipecat"]["trafs"]  # Robins test väljer inte modell
                print(f"steg {steg}: {json.dumps(r, ensure_ascii=False)}", flush=True)
                if poang > bast:
                    bast = poang
                    torch.save(model.state_dict(), ut / "basta.pt")
            if steg >= steg_tot:
                break
    model.load_state_dict(torch.load(ut / "basta.pt"))
    resultat["svensk"] = {}
    for k, r in test.items():
        y = np.array([x["etikett"] for x in r])
        p = kor(model, r)
        resultat["svensk"][k] = matt(p, y)
        resultat["svensk"][k]["vid_0.9"] = matt(p, y, 0.9)
        np.save(ut / f"p_{k}.npy", np.stack([p, y]))
    print("Svensk Smart Turn:", json.dumps(resultat["svensk"], ensure_ascii=False), flush=True)
    (ut / "resultat.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")

    # ONNX som v3 (input_features (1,80,800) -> sannolikhet (1,1)), så att turslut.py kan köra den på processorn
    class Ut(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_features):
            return torch.sigmoid(self.m(input_features)).reshape(-1, 1)
    model.float().cpu().eval()
    torch.onnx.export(Ut(model), torch.zeros(1, 80, 800), str(ut / "smart-turn-sv.onnx"), input_names=["input_features"],
                      output_names=["logits"], opset_version=18, dynamic_axes={"input_features": {0: "b"}, "logits": {0: "b"}},
                      dynamo=False)
    print(f"klart på {time.time() - t0:.0f} s: {ut / 'smart-turn-sv.onnx'}", flush=True)


if __name__ == "__main__":
    main()
