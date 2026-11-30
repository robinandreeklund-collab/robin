"""Snabbare T3 (Chatterbox talpolletter) med statisk KV-cache och CUDA-graf.

Varför: T3 är en liten Llama (30 lager, 1024 brett) som genererar en talpollett i taget. Med HuggingFace-koden tar
varje pollett ~14 ms, nästan bara för att Python skickar ~400 små GPU-anrop, ett i taget. När ansiktsservern samtidigt
använder grafikkortet blir det värre, och rösten hinner inte med realtid (25 polletter/s) -> hack.

Här görs ett helt steg (sampla nästa pollett ur förra stegets logits, slå upp dess inbäddning, kör de 30 lagren,
räkna nya logits) som en enda inspelad CUDA-graf som spelas upp med ett anrop. KV-cachen ligger i fasta buffertar
och allt läge (position, vilka polletter som redan använts) uppdateras inne i grafen; Python läser bara ut
polletten (en synkronisering per pollett). Samplingen är densamma som i Chatterbox: CFG, repetitionsstraff, temperatur
och min_p (top_p = 1 gör ingenting). Ingen triton/torch.compile behövs (finns inte på Windows här).

  fast = FastT3(tts.t3)
  for tok in fast.generate(embeds, ...):   # int, en i taget
"""
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


class FastT3:
    def __init__(self, t3, max_len: int = 1024):
        self.t3 = t3
        self.tf = t3.tfmr
        self.hp = t3.hp
        cfg = t3.cfg
        self.L, self.H, self.D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim
        self.max_len = max_len
        p = next(t3.parameters())
        dev, dt = p.device, p.dtype
        self.dev, self.dt = dev, dt
        self.K = torch.zeros(self.L, 2, self.H, max_len, self.D, device=dev, dtype=dt)
        self.V = torch.zeros_like(self.K)
        self.ar = torch.arange(max_len, device=dev)
        V = self.hp.speech_tokens_dict_size
        # Grafens fasta in- och utdata
        self.logits = torch.zeros(2, V, device=dev, dtype=dt)       # förra stegets logits (cond, uncond)
        self.seen = torch.zeros(V, device=dev, dtype=torch.bool)    # polletter som redan använts (repetitionsstraff)
        self.cpos = torch.zeros(1, device=dev, dtype=torch.long)    # nästa plats i KV-cachen
        self.spos = torch.zeros(1, device=dev, dtype=torch.long)    # nästa talpositionsinbäddning
        self.tok = torch.zeros(1, 1, device=dev, dtype=torch.long)  # utdata: samplad pollett
        self.params = torch.zeros(4, device=dev, dtype=torch.float32)  # cfg_weight, temperatur, rep.straff, min_p
        self.graph = None

    # ---- transformern, för T nya positioner (T=1 i grafen, T=hela prefixet vid start) ----
    def _forward(self, x, pos):
        """x: (2, T, C), pos: (T,) cache-positioner. Skriver K/V och ger sista lagrets utdata (2, T, C)."""
        B, T, _ = x.shape
        cos, sin = self.tf.rotary_emb(x, pos.view(1, T).expand(B, T))
        mask = (self.ar.view(1, -1) <= pos.view(-1, 1)).view(1, 1, T, self.max_len)
        for l, layer in enumerate(self.tf.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(B, T, self.H, self.D).transpose(1, 2)
            k = a.k_proj(h).view(B, T, self.H, self.D).transpose(1, 2)
            v = a.v_proj(h).view(B, T, self.H, self.D).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.K[l].index_copy_(2, pos, k)
            self.V[l].index_copy_(2, pos, v)
            o = F.scaled_dot_product_attention(q, self.K[l], self.V[l], attn_mask=mask)
            x = x + a.o_proj(o.transpose(1, 2).reshape(B, T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.tf.norm(x)

    def _step(self):
        """Ett helt steg, inspelningsbart: sampla ur self.logits, kör polletten genom modellen, nya self.logits."""
        cfg_w, temp, rep, min_p = self.params[0], self.params[1], self.params[2], self.params[3]
        c, u = self.logits[0:1].float(), self.logits[1:2].float()
        s = c + cfg_w * (c - u)
        s = torch.where(self.seen, torch.where(s < 0, s * rep, s / rep), s)  # som RepetitionPenaltyLogitsProcessor
        s = s / temp
        probs = torch.softmax(s, dim=-1)
        s = s.masked_fill(probs < min_p * probs.max(dim=-1, keepdim=True).values, float("-inf"))  # MinP
        nxt = torch.multinomial(torch.softmax(s, dim=-1), 1)  # (1, 1)
        self.tok.copy_(nxt)
        self.seen.index_fill_(0, nxt.view(-1), True)
        emb = self.t3.speech_emb(nxt) + self.t3.speech_pos_emb.emb(self.spos).view(1, 1, -1)
        hid = self._forward(torch.cat([emb, emb]).to(self.dt), self.cpos)
        self.logits.copy_(self.t3.speech_head(hid[:, -1]))
        self.cpos.add_(1)
        self.spos.add_(1)

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        save = [t.clone() for t in (self.logits, self.seen, self.cpos, self.spos)]
        self.cpos.fill_(self.max_len - 2)
        self.params.copy_(torch.tensor([0.5, 0.8, 2.0, 0.05]))
        with torch.cuda.stream(s):
            for _ in range(3):  # uppvärmning före inspelning
                self.cpos.fill_(self.max_len - 2)
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.cpos.fill_(self.max_len - 2)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step()
        for t, v in zip((self.logits, self.seen, self.cpos, self.spos), save):
            t.copy_(v)
        self.graph = g

    @torch.inference_mode()
    def generate(self, embeds, cfg_weight=0.5, temperature=0.8, repetition_penalty=2.0, min_p=0.05,
                 max_new_tokens=1000):
        """embeds: (2, P, C) från t3.prepare_input_embeds (med CFG). Ger talpolletter (int) tills stopp."""
        if self.graph is None:
            self._capture()
        hp = self.hp
        bos = torch.tensor([[hp.start_speech_token]], device=self.dev)
        bos_embed = self.t3.speech_emb(bos) + self.t3.speech_pos_emb.get_fixed_embedding(0)
        x = torch.cat([embeds, torch.cat([bos_embed, bos_embed])], dim=1).to(self.dt)
        P = x.shape[1]
        max_new_tokens = min(max_new_tokens, self.max_len - P - 1)
        hid = self._forward(x, self.ar[:P])
        self.logits.copy_(self.t3.speech_head(hid[:, -1]))
        self.seen.zero_()
        self.seen[hp.start_speech_token] = True
        self.cpos.fill_(P)
        self.spos.fill_(1)
        self.params.copy_(torch.tensor([cfg_weight, temperature, repetition_penalty, min_p]))
        stop = hp.stop_speech_token
        for _ in range(max_new_tokens):
            self.graph.replay()
            t = int(self.tok.item())
            if t == stop:
                return
            yield t
