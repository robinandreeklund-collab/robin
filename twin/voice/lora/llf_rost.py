"""Röst-LoRA med LLF-inspelningarna: tränar några varianter av datan och jämför dem mot riktiga Robin.

Valideringen är densamma för alla varianter: "Berätta ett minne" ur LLF-tagningarna (test.jsonl från
llf_forbered.py), som ingen variant tränas på. Lägst förlust där = närmast hur Robin faktiskt låter.

  varianter                          träningsdata
  allt                               nuvarande 250 yttranden (Pocket, videorna, appen) + LLF
  utan_video                         som allt, men utan de två gamla videorna (kan vara AI-genererade)
  llf_samtal                         bara LLF + appens samtal (utan Pocket och videorna)

Grafikkortet behövs helt: stoppa tvillingen först (start_tvillingen.ps1 -Stoppa). Allt hamnar i
twin/private/voice_lora_llf/ (gitignorerat). Nuvarande röst (twin/private/voice_lora/lora) rörs inte.

  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/llf_rost.py data
  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/llf_rost.py trana <variant> [--steg 600]
  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/llf_rost.py gammal     (nuvarande LoRA mot samma validering)
  twin/gpu/.venv/Scripts/python.exe twin/voice/lora/llf_rost.py prov       (samma meningar med varje röst + likhet)
"""
import json
import sys
from pathlib import Path

TWIN = Path("C:/Users/robin/Documents/robin/twin")
GAMMAL = TWIN / "private" / "voice_lora"
UT = TWIN / "private" / "voice_lora_llf"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def las(p):
    return [json.loads(r) for r in open(p, encoding="utf-8") if r.strip()]


def kalla(rad):
    n = Path(rad["audio"]).stem
    if n.startswith("llf_"):
        return "llf"
    if n.startswith("samtal_"):
        return "samtal"
    if n.startswith(("inspelning_", "20261130_145831")):
        return "video"
    return "pocket"


VARIANTER = {"allt": {"llf", "samtal", "video", "pocket"}, "utan_video": {"llf", "samtal", "pocket"},
             "llf_samtal": {"llf", "samtal"}}


def data():
    gamla = las(GAMMAL / "train.jsonl") + las(GAMMAL / "val.jsonl")
    llf = las(UT / "llf.jsonl")
    test = las(UT / "test.jsonl")
    for v, kallor in VARIANTER.items():
        d = UT / v
        d.mkdir(parents=True, exist_ok=True)
        rader = [r for r in gamla + llf if kalla(r) in kallor]
        with open(d / "train.jsonl", "w", encoding="utf-8") as f:
            for r in rader:
                f.write(json.dumps({"audio": r["audio"], "text": r["text"]}, ensure_ascii=False) + "\n")
        with open(d / "val.jsonl", "w", encoding="utf-8") as f:
            for r in test:
                f.write(json.dumps({"audio": r["audio"], "text": r["text"]}, ensure_ascii=False) + "\n")
        per = {k: sum(1 for r in rader if kalla(r) == k) for k in sorted(kallor)}
        print(f"{v}: {len(rader)} yttranden {per}, validering {len(test)} (LLF, Berätta ett minne)", flush=True)


def trana(variant, argv):
    import trana as tr
    tr.DATA = UT / variant
    sys.argv = ["trana.py", "--ut", str(UT / variant / "lora"), *argv]
    tr.main()


def gammal():
    """Valideringsförlusten för den nuvarande röst-LoRA:n på samma LLF-validering (0 steg, gamla vikterna laddade)."""
    import torch
    import trana as tr
    from safetensors.torch import load_file
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    tr.DATA = UT / "allt"
    orig = VoxCPM2Model.from_local.__func__

    def from_local(cls, *a, **k):
        m = orig(cls, *a, **k)
        sd = load_file(str(GAMMAL / "lora" / "lora_weights.safetensors"))
        fel = m.load_state_dict(sd, strict=False)
        assert not fel.unexpected_keys, fel.unexpected_keys[:5]
        print(f"nuvarande röst-LoRA laddad ({len(sd)} vikter)", flush=True)
        return m
    VoxCPM2Model.from_local = classmethod(from_local)
    sys.argv = ["trana.py", "--steg", "1", "--val-var", "1000", "--ut", str(UT / "_gammal_tmp")]  # steg 0 = gamla vikterna
    try:
        tr.main()
    except ZeroDivisionError:
        pass


MENINGAR = ["Hej! Vad kul att du hörde av dig. Hur har du haft det idag?",
            "Jag kör allt lokalt på ett grafikkort hemma, så inget lämnar huset.",
            "Ellie, nu är det dags att borsta tänderna, sen läser vi en saga.",
            "Det där tycker jag faktiskt är en riktigt bra idé, vi kör på det."]


def prov():
    """Samma meningar med basrösten, nuvarande LoRA och varje ny variant. Röstlikhet (WavLM) mot riktiga Robin i
    testklippen och ordfel (KB-Whisper). Ljudet sparas i twin/private/eval/rost_llf/ för att lyssna."""
    import re
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, str(TWIN / "voice"))
    import voice_server_vox as vs
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from transformers import AutoFeatureExtractor, WavLMForXVector
    from voxcpm import VoxCPM
    ut = TWIN / "private" / "eval" / "rost_llf"
    ut.mkdir(parents=True, exist_ok=True)
    vs.M = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cuda")
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().cuda()

    def emb(w16):
        with torch.no_grad():
            e = sv(**fe(w16, sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings[0].cpu().numpy()
        return e / np.linalg.norm(e)
    test = las(UT / "test.jsonl")
    ref = np.mean([emb(librosa.load(r["audio"], sr=16000)[0]) for r in test], 0)
    ref /= np.linalg.norm(ref)
    path = snapshot_download("KBLab/kb-whisper-large", allow_patterns=["config.json", "preprocessor_config.json",
                             "model.bin", "tokenizer.json", "vocabulary.json"], local_files_only=True)
    asr = WhisperModel(path, device="cuda", compute_type="int8_float16")
    norm = lambda t: re.sub(r"[^\wåäö ]", "", t.lower()).split()

    def wer(a, b):
        a, b = norm(a), norm(b)
        d = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            p, d[0] = d[0], i
            for j in range(1, len(b) + 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
        return d[-1] / max(1, len(a))
    roster = [("bas", None), ("nuvarande", GAMMAL / "lora")] + \
        [(v, UT / v / "lora") for v in VARIANTER if (UT / v / "lora" / "lora_weights.safetensors").exists()]
    res = {}
    for namn, d in roster:
        vs.satt_lora(False)
        vs._LORA.clear()
        if d is not None:
            vs.LORA_DIR = d
            vs.las_lora(vs.M)
        lik, fel = [], []
        for i, m in enumerate(MENINGAR):
            torch.manual_seed(i)
            w = np.concatenate(list(vs.tala(m)))
            sf.write(ut / f"{namn}_{i}.wav", w, vs.SR_UT)
            w16 = librosa.resample(w, orig_sr=vs.SR_UT, target_sr=16000)
            lik.append(float(emb(w16) @ ref))
            segs, _ = asr.transcribe(w16, language="sv", beam_size=5)
            fel.append(wer(m, " ".join(s.text for s in segs)))
        res[namn] = {"likhet": round(float(np.mean(lik)), 4), "ordfel": round(float(np.mean(fel)), 3)}
        print(f"{namn:12s} likhet mot riktiga Robin {res[namn]['likhet']:.4f}, ordfel {res[namn]['ordfel']:.3f}",
              flush=True)
    tak = [float(emb(librosa.load(r["audio"], sr=16000)[0]) @ ref) for r in test]
    print(f"tak (testklippen själva mot medelvärdet): {np.mean(tak):.4f}", flush=True)
    (UT / "prov.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    steg = sys.argv[1] if sys.argv[1:] else "data"
    if steg == "data":
        data()
    elif steg == "trana":
        trana(sys.argv[2], sys.argv[3:])
    elif steg == "gammal":
        gammal()
    elif steg == "prov":
        prov()
    else:
        sys.exit(__doc__)
