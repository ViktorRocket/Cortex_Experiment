"""Intrinsic plasticity on the 16 axon outputs of every F, V and A cell (spec 4.9, N30).

Never touches A's logits, V's value or F's mu and log sigma^2. The axon readout
R_ax itself is fixed; only the gain a and the offset c move, and only here.
"""
from __future__ import annotations

import torch

from ..config import Config


class Homeostasis:
    def __init__(self, cfg: Config, units: int, device):
        self.cfg = cfg
        z = dict(device=device)
        self.m = torch.zeros(units, cfg.axon, **z)
        self.v = torch.ones(units, cfg.axon, **z)
        self.a = torch.ones(units, cfg.axon, **z)
        self.c = torch.zeros(units, cfg.axon, **z)

    @torch.no_grad()
    def update(self, y: torch.Tensor) -> None:
        """y: the outputs actually written (a and c applied)."""
        c = self.cfg
        if not c.homeostasis:
            return
        r = c.homeo_rate
        d = y - self.m                                   # delta from the old mean
        self.m.add_(d, alpha=r)
        self.v.mul_(c.homeo_ema).add_(d * d, alpha=1.0 - c.homeo_ema)
        gain = 1.0 + r * (1.0 / torch.clamp(torch.sqrt(self.v), min=1e-6) - 1.0)   # updated v
        self.a.mul_(gain).clamp_(c.homeo_gain_min, c.homeo_gain_max)
        self.c.sub_(self.m, alpha=r)                      # updated m

    def state_dict(self) -> dict:
        return {"m": self.m, "v": self.v, "a": self.a, "c": self.c}

    def load_state_dict(self, s: dict) -> None:
        for k in ("m", "v", "a", "c"):
            getattr(self, k).copy_(s[k])
