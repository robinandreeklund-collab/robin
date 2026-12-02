"""LoRA för Avatar Forcings rörelsetransformer: små tilläggsvikter (A, B) bredvid de linjära lagren, så att modellen kan
lära sig Robins rörelsestil utan att originalvikterna ändras. SKALA styr hur mycket som används: 1 när han pratar
(det är tal den är tränad på), 0 när han lyssnar (lyssnandet lämnas som originalet).
"""
import math

import torch
import torch.nn as nn

SKALA = [1.0]  # ändras av af_motor (tal/lyssnande)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)  # börjar som originalet
        self.scale = alpha / r
        self.A.to(base.weight.device)
        self.B.to(base.weight.device)

    @property
    def weight(self):  # vissa ställen läser .weight direkt
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if SKALA[0] == 0:
            return y
        return y + self.B(self.A(x.to(self.A.weight.dtype))).to(y.dtype) * (self.scale * SKALA[0])


MAL = ("qkv", "proj", "q", "kv", "fc1", "fc2", "to_q", "to_kv", "to_out")


def lagg_till(transformer: nn.Module, r: int = 16, alpha: float = 16.0) -> list[nn.Parameter]:
    """Byter de linjära lagren i transformerns block mot LoRALinear. Ger de nya (träningsbara) parametrarna."""
    params = []
    for block in transformer.blocks:
        for parent in block.modules():
            for namn, barn in list(parent.named_children()):
                if isinstance(barn, nn.Linear) and namn in MAL:
                    ny = LoRALinear(barn, r, alpha)
                    setattr(parent, namn, ny)
                    params += [ny.A.weight, ny.B.weight]
    return params


def tillstand(transformer: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in transformer.state_dict().items() if ".A." in k or ".B." in k}


def ladda(transformer: nn.Module, sd: dict, r: int = 16, alpha: float = 16.0):
    lagg_till(transformer, r, alpha)
    saknas = transformer.load_state_dict(sd, strict=False)
    assert not saknas.unexpected_keys, saknas.unexpected_keys
