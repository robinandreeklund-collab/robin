"""Strömmande röst med Chatterbox Multilingual: ljudet kommer i bitar medan meningen fortfarande genereras.

Chatterbox gör tal i två steg: T3 genererar talpolletter (25 per sekund ljud) en i taget, och S3Gen gör om dem till
ljud. Här körs T3 som en generator; efter de första ~10 polletterna (0,4 s ljud) avkodas det som finns och skickas,
sedan i bitar om ~1 s. Varje avkodning görs om på alla polletter hittills (S3Gen är inte kausal), och bara det nya
ljudet lämnas ut, med en kort överlappning (övertoning) vid skarven och lite ljud kvarhållet i slutet tills nästa bit.

  tts = StreamTTS(ChatterboxMultilingualTTS.from_pretrained("cuda"), "ljud/referens_18s.wav")
  for chunk in tts.stream("Hej gumman, hur var det i skolan?"):   # float32-arrayer, 24 kHz
      ...
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from chatterbox.models.s3tokenizer import drop_invalid_tokens
from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer
from chatterbox.models.t3.inference.t3_hf_backend import T3HuggingfaceBackend
from chatterbox.mtl_tts import punc_norm
from transformers.generation.logits_process import (MinPLogitsWarper, RepetitionPenaltyLogitsProcessor,
                                                    TopPLogitsWarper)

SR = 24000
HOLD = int(0.48 * SR)      # sista 12 polletterna kvarhålls: avkodaren behöver framåtblick (test_skarvar.py: 4 -> 12 halverade skarvfelet)
FADE = int(0.02 * SR)      # övertoning vid skarvarna
SPT = SR // 25             # ljudprov per talpollett (25 polletter per sekund)
CTX = 50                   # polletter bakåtkontext vid avkodning av en bit (ca 2 s)
FAST = True                # utan uttalskontroll (se _tokens)
CFM_STEPS = 5              # avkodningssteg (standard 10): 0,21 s i stället för 0,45 s per bit


class StreamTTS:
    def __init__(self, tts, ref_wav: str, exaggeration: float = 0.5, cfm_steps: int = 10, fast: bool = True):
        self.tts = tts
        self.fast = None
        if fast:  # T3 som CUDA-graf: 138 polletter/s mot 51 (se fast_t3.py)
            from fast_t3 import FastT3
            self.fast = FastT3(tts.t3)
        self.cfm_steps = cfm_steps  # avkodningssteg: 10 = Chatterbox standard (bäst ljud), 5 = snabbare men sämre
        tts.prepare_conditionals(ref_wav, exaggeration=exaggeration)  # en gång, inte per mening
        self.sr = tts.sr
        self.fixed_noise = True
        self._install_fixed_noise()

    def _install_fixed_noise(self):
        """Samma brus för samma ställe i talet i varje avkodning (som CosyVoice: rand_noise; avstängt i Chatterbox).
        Varje bit avkodas om med lite överlapp. Med nytt slumpbrus varje gång passade skarvarna inte ihop: små hack
        och ett metalliskt, robotaktigt ljud. Avkodaren tar emot bruset för talets del som `noised_mels`."""
        dec = self.tts.s3gen.flow.decoder
        if getattr(dec, "_fixed_noise_installed", False):
            return
        g = torch.Generator(device=self.tts.device).manual_seed(20261130)
        noise = torch.randn(1, 80, 50 * 300, device=self.tts.device, generator=g)  # 300 s tal (50 mel-rutor/s)
        orig = dec.forward

        def forward(*args, **kw):
            off, n = getattr(dec, "_noise_off", None), getattr(dec, "_noise_len", 0)
            if off is not None and kw.get("noised_mels") is None and off + n <= noise.shape[2]:
                kw["noised_mels"] = noise[:, :, off:off + n].to(kw["mu"].dtype)
            return orig(*args, **kw)
        dec.forward = forward
        dec._fixed_noise_installed = True

    def _tokens(self, text: str, cfg_weight=0.5, temperature=0.8, repetition_penalty=2.0, min_p=0.05, top_p=1.0,
                max_new_tokens=1000):
        """T3:s genereringsslinga (från chatterbox/models/t3/t3.py) som generator: en talpollett (int) i taget."""
        tts, t3 = self.tts, self.tts.t3
        text_tokens = tts.tokenizer.text_to_tokens(punc_norm(text), language_id="sv").to(tts.device)
        text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # två sekvenser för CFG
        text_tokens = F.pad(F.pad(text_tokens, (1, 0), value=t3.hp.start_text_token), (0, 1), value=t3.hp.stop_text_token)
        embeds, len_cond = t3.prepare_input_embeds(t3_cond=tts.conds.t3, text_tokens=text_tokens,
                                                   speech_tokens=t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1]),
                                                   cfg_weight=cfg_weight)
        if self.fast is not None:
            yield from self.fast.generate(embeds, cfg_weight=cfg_weight, temperature=temperature,
                                          repetition_penalty=repetition_penalty, min_p=min_p,
                                          max_new_tokens=max_new_tokens)
            return
        # Uttalskontrollen (AlignmentStreamAnalyzer) kräver attentionvärden, vilket tvingar fram långsam "eager"-
        # attention: 40 polletter/s mot 70 utan (realtid = 25). Utan den skyddar längdtaket mot babbel.
        analyzer = None
        if not FAST:
            analyzer = AlignmentStreamAnalyzer(t3.tfmr, None, text_tokens_slice=(len_cond, len_cond + text_tokens.size(-1)),
                                               alignment_layer_idx=9, eos_idx=t3.hp.stop_speech_token)
        model = T3HuggingfaceBackend(config=t3.cfg, llama=t3.tfmr, speech_enc=t3.speech_emb,
                                     speech_head=t3.speech_head, alignment_stream_analyzer=analyzer)
        att = not FAST
        dev = embeds.device
        bos = torch.tensor([[t3.hp.start_speech_token]], dtype=torch.long, device=dev)
        bos_embed = t3.speech_emb(bos) + t3.speech_pos_emb.get_fixed_embedding(0)
        out = model(inputs_embeds=torch.cat([embeds, torch.cat([bos_embed, bos_embed])], dim=1), past_key_values=None,
                    use_cache=True, output_attentions=att, output_hidden_states=True, return_dict=True)
        past, generated = out.past_key_values, bos.clone()
        top_p_w, min_p_w = TopPLogitsWarper(top_p=top_p), MinPLogitsWarper(min_p=min_p)
        rep = RepetitionPenaltyLogitsProcessor(penalty=float(repetition_penalty))
        for i in range(max_new_tokens):
            step = out.logits[:, -1, :]
            logits = step[0:1] + cfg_weight * (step[0:1] - step[1:2])
            if analyzer is not None:
                logits = analyzer.step(logits, next_token=generated[0, -1].item())
            logits = rep(generated[:1], logits)
            logits = top_p_w(generated[:1], min_p_w(generated[:1], logits / temperature))
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            if nxt.view(-1) == t3.hp.stop_speech_token:
                return
            generated = torch.cat([generated, nxt], dim=1)
            yield int(nxt)
            emb = t3.speech_emb(nxt) + t3.speech_pos_emb.get_fixed_embedding(i + 1)
            out = model(inputs_embeds=torch.cat([emb, emb]), past_key_values=past, output_attentions=att,
                        output_hidden_states=True, return_dict=True)
            past = out.past_key_values

    def _decode(self, tokens: list, start: int = 0, final: bool = True) -> np.ndarray:
        """Avkodar polletterna från index `start`. Varje pollett blir exakt SPT ljudprov.
        final=False: modellens strömningsläge. De sista 3 polletterna (dess "framåtblick") avkodas inte än, så att
        biten inte rundas av som om meningen tog slut där; de kommer med i nästa bit."""
        s3 = self.tts.s3gen
        toks = drop_invalid_tokens(torch.tensor(tokens[start:], device=self.tts.device))
        if toks.numel() <= (0 if final else 3):
            return np.zeros(0, dtype=np.float32)
        dec = s3.flow.decoder
        if self.fixed_noise:  # 2 mel-rutor per talpollett; positionen räknas från meningens början
            dec._noise_off, dec._noise_len = 2 * start, 2 * toks.numel()
        try:
            mels = s3.flow_inference(toks, ref_dict=self.tts.conds.gen, n_cfm_timesteps=self.cfm_steps, finalize=final)
        finally:
            dec._noise_off = None
        wav, _ = s3.hift_inference(mels.to(dtype=s3.dtype), None)
        if start == 0:  # samma mjuka start som Chatterbox (mot "läckage" från referensklippet)
            wav[:, :len(s3.trim_fade)] *= s3.trim_fade
        return wav.squeeze(0).float().cpu().numpy()

    @torch.inference_mode()
    def stream(self, text: str, first: int = 28, every: int = 25, stats: dict | None = None):
        """Ger ljudbitar (float32, 24 kHz) så fort de finns. stats fylls med tider om den skickas in."""
        t0 = time.perf_counter()
        tokens, emitted, prev_tail, next_at, n_chunks = [], 0, None, first, 0
        max_tokens = int(len(text) * 25 / 11) + 40  # tak: aldrig mycket längre än texten tar att säga

        def emit(wav, final):
            nonlocal emitted, prev_tail
            end = len(wav) if final else max(emitted, len(wav) - HOLD)
            if end <= emitted:
                return None
            piece = wav[emitted:end].copy()
            if prev_tail is not None and len(piece) > FADE:  # mjuk skarv mot förra bitens slut
                ramp = np.linspace(0, 1, FADE, dtype=np.float32)
                piece[:FADE] = piece[:FADE] * ramp + prev_tail[:FADE] * (1 - ramp)
            prev_tail = wav[end:end + FADE] if end + FADE <= len(wav) else None
            emitted = end
            return piece

        def window_decode(final):
            # Bara ett fönster: CTX polletter före det som redan skickats. Ljudet läggs på rätt plats i
            # helheten (pollett i = prov SPT*i), så att emit() kan räkna som om allt avkodats.
            w0 = max(0, emitted // SPT - CTX)
            gate.clear()
            try:
                part = self._decode(tokens, w0, final=True)
            finally:
                gate.set()
            # (finalize=False har ett fel i Chatterbox, masklängd; HOLD täcker i stället)
            full = np.zeros(SPT * w0 + len(part), dtype=np.float32)
            full[SPT * w0:] = part
            return emit(full, final)

        # T3 genererar i en egen tråd och lämnar polletter i en kö; den här tråden avkodar dem bit för bit.
        import queue
        import threading
        q = queue.Queue()
        halt = threading.Event()  # sätts om lyssnaren slutar läsa (avbrutet svar)
        # T3 och avkodningen turas om: körda samtidigt trängdes de (om Python-låset och GPU-kön) så att första
        # biten tog 0,82 s i stället för 0,34. Med FastT3 (5x realtid) räcker det gott att T3 väntar under avkodning.
        gate = threading.Event()
        gate.set()

        def producer():
            with torch.inference_mode():
                try:
                    for tok in self._tokens(text, max_new_tokens=max_tokens):
                        if self.fast is not None:
                            gate.wait()
                        if halt.is_set():
                            break
                        q.put(tok)
                finally:
                    q.put(None)
        th = threading.Thread(target=producer, daemon=True)
        th.start()

        def first_out():
            if stats is not None and "first" not in stats:
                stats["first"] = time.perf_counter() - t0
        try:
            done = False
            while not done:
                tok = q.get()
                if tok is None:
                    break
                tokens.append(tok)
                while not q.empty():  # ta allt som hunnit bli klart medan förra biten avkodades
                    t2 = q.get()
                    if t2 is None:
                        done = True
                        break
                    tokens.append(t2)
                if not done and len(tokens) >= next_at:
                    piece = window_decode(final=False)
                    # Bitarna växer gradvis (28, 15, sedan 25 polletter; 28 ger 0,64 s ljud efter kvarhållningen på 12, så att
                    # webbläsarens buffert på 0,5 s räcker redan med första biten, och nästa bit hinner fram; 17 gav små uppehåll): kort första bit för snabb start, sedan hinner
                    # resten av kedjan (ansiktet) ikapp utan uppehåll.
                    n_chunks += 1
                    next_at = len(tokens) + (15 if n_chunks == 1 else 25 if n_chunks == 2 else every)
                    if piece is not None:
                        first_out()
                        yield piece
            if tokens:
                piece = window_decode(final=True)
                if piece is not None:
                    first_out()
                    yield piece
        finally:
            # FastT3 har en enda uppsättning buffertar: nästa mening får inte börja förrän den här tråden är klar
            # (t.ex. om lyssnaren kopplade ner mitt i).
            halt.set()
            gate.set()
            th.join()
        if stats is not None:
            stats["total"] = time.perf_counter() - t0
            stats["audio"] = emitted / SR
