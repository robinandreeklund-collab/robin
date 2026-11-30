"""Jämför T3 med HuggingFace-koden (stream_tts._tokens) mot FastT3 (CUDA-graf): samma logits? fart? röstlikhet?
Sparar prov i prov/fast_*.wav."""
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm  # noqa: E402
from chatterbox.models.t3.inference.t3_hf_backend import T3HuggingfaceBackend  # noqa: E402
from fast_t3 import FastT3  # noqa: E402
from stream_tts import StreamTTS  # noqa: E402

REF = str(HERE / "ljud" / "referens_laptop.wav")
tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
st = StreamTTS(tts, REF, cfm_steps=5, fast=False)  # HF-vägen att jämföra med
t3 = tts.t3
fast = FastT3(t3)
ve = tts.ve
ref_e = ve.embeds_from_wavs([librosa.load(REF, sr=16000)[0]], sample_rate=16000)[0]


def embeds_for(text):
    tt = tts.tokenizer.text_to_tokens(punc_norm(text), language_id="sv").to(tts.device)
    tt = torch.cat([tt, tt], dim=0)
    tt = F.pad(F.pad(tt, (1, 0), value=t3.hp.start_text_token), (0, 1), value=t3.hp.stop_text_token)
    e, _ = t3.prepare_input_embeds(t3_cond=tts.conds.t3, text_tokens=tt,
                                   speech_tokens=t3.hp.start_speech_token * torch.ones_like(tt[:, :1]), cfg_weight=0.5)
    return e


def sim(wav):
    e = ve.embeds_from_wavs([librosa.resample(wav, orig_sr=24000, target_sr=16000)], sample_rate=16000)[0]
    return float(np.dot(e, ref_e) / np.linalg.norm(e) / np.linalg.norm(ref_e))


def decode(toks):
    return st._decode(toks, 0, final=True)


text = "Hej gumman! Vet du vad, jag tycker vi cyklar ner till sjön i helgen, om vädret håller."
with torch.inference_mode():
    # 1) Samma logits efter prefixet?
    e = embeds_for(text)
    bos = torch.tensor([[t3.hp.start_speech_token]], device="cuda")
    be = t3.speech_emb(bos) + t3.speech_pos_emb.get_fixed_embedding(0)
    x = torch.cat([e, torch.cat([be, be])], dim=1)
    model = T3HuggingfaceBackend(config=t3.cfg, llama=t3.tfmr, speech_enc=t3.speech_emb, speech_head=t3.speech_head)
    ref_logits = model(inputs_embeds=x, use_cache=True, output_hidden_states=True, return_dict=True).logits[:, -1]
    my = t3.speech_head(fast._forward(x, fast.ar[:x.shape[1]])[:, -1])
    print(f"logits: största skillnad {float((ref_logits - my).abs().max()):.2e} (storlek {float(ref_logits.abs().max()):.1f})")

    # 2) Fart
    for name, gen in (("HF", lambda: [int(t) for t in st._tokens(text)]),
                      ("snabb", lambda: list(fast.generate(embeds_for(text))))):
        for _ in range(2):
            gen()
        sims, rates = [], []
        for k in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            toks = gen()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            rates.append(len(toks) / dt)
            w = decode(toks)
            sims.append(sim(w))
            sf.write(str(HERE / "prov" / f"fast_{name}_{k}.wav"), w, 24000)
        print(f"{name:6s}: {np.mean(rates):5.0f} polletter/s (realtid 25), röstlikhet {np.mean(sims):.3f}, "
              f"{len(toks)} polletter", flush=True)
