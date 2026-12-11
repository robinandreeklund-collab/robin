"""Mindre grafikminne för minnets två modeller (bge-m3 och rerankern, båda XLM-R) utan att träna om dem:
  * ordtabellen (250 002 x 1024, nästan halva modellen) ligger i vanligt minne; bara frågans rader flyttas till kortet.
    Exakt samma tal som förut.
  * int8=True: de linjära lagren har vikten i int8 med en skala per GRUPP vikter och räknas i modellens vanliga precision.
    Med en skala per rad (som rösten, twin/voice/vox_snabb.py) tappades 2 av 355 testfrågor ur topp 5 (2026-12-10)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


GRUPP = 32


class Int8(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.form = lin.weight.shape
        w = lin.weight.data.float().reshape(self.form[0], -1, GRUPP)  # alla lagrens bredd är delbar med 32 (1024, 4096)
        skala = (w.abs().amax(2, keepdim=True) / 127).clamp_min(1e-6)
        self.register_buffer("w8", (w / skala).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("skala", skala.to(lin.weight.dtype))
        self.bias = lin.bias

    def forward(self, x):
        return F.linear(x, (self.w8 * self.skala).view(self.form).to(x.dtype), self.bias)


class Ordtabell(nn.Module):
    """nn.Embedding med vikten i vanligt minne (utanför modulens parametrar, så .to(kortet) flyttar den inte)."""

    def __init__(self, emb: nn.Embedding, enhet):
        super().__init__()
        self._vikt = [emb.weight.data.cpu()]
        self.enhet = enhet
        self.padding_idx = emb.padding_idx

    def forward(self, ids):
        return F.embedding(ids.cpu(), self._vikt[0]).to(self.enhet, non_blocking=True)


def latta(modell: nn.Module, enhet, int8: bool = True) -> nn.Module:
    """Ska köras medan modellen ligger i vanligt minne. Returnerar modellen på `enhet`."""
    def byt(m):
        for namn, b in list(m.named_children()):
            if isinstance(b, nn.Embedding) and b.num_embeddings > 50_000:
                setattr(m, namn, Ordtabell(b, enhet))
            elif int8 and isinstance(b, nn.Linear):
                setattr(m, namn, Int8(b))
            else:
                byt(b)
    byt(modell)
    return modell.to(enhet).eval()
