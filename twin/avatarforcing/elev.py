"""Elevens LoRA (destill.py): små tilläggsvikter som låter Avatar Forcing göra ett block i K steg och en variant i
stället för 8 steg i tre varianter. Ligger ovanpå ansiktets egen LoRA (lora.py) och är bara på när PA[0]."""
import math

import torch.nn as nn

import lora


class DLinear(nn.Module):
    PA = [False]

    def __init__(self, base: nn.Module, r: int, alpha: float):
        super().__init__()
        self.base = base
        w = base.weight
        self.A = nn.Linear(w.shape[1], r, bias=False, device=w.device)
        self.B = nn.Linear(r, w.shape[0], bias=False, device=w.device)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if not DLinear.PA[0]:
            return y
        return y + self.B(self.A(x.to(self.A.weight.dtype))).to(y.dtype) * self.scale


def lagg_till(tr: nn.Module, r: int, alpha: float) -> list:
    params = []
    for block in tr.blocks:
        for parent in list(block.modules()):
            if isinstance(parent, (DLinear, lora.LoRALinear)):
                continue
            for namn, barn in list(parent.named_children()):
                if namn in lora.MAL and isinstance(barn, (nn.Linear, lora.LoRALinear)):
                    ny = DLinear(barn, r, alpha)
                    setattr(parent, namn, ny)
                    params += [ny.A.weight, ny.B.weight]
    return params


def tillstand(tr: nn.Module) -> dict:
    return {n: (m.A.weight.detach().cpu(), m.B.weight.detach().cpu()) for n, m in tr.named_modules()
            if isinstance(m, DLinear)}


def ladda(tr: nn.Module, sd: dict):
    for n, m in tr.named_modules():
        if isinstance(m, DLinear):
            a, b = sd[n]
            m.A.weight.data.copy_(a)
            m.B.weight.data.copy_(b)
