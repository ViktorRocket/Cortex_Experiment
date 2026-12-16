"""Batched Adam (spec 4.12, G5, N33).

PyTorch's fused Adam kernel applied to a list of views of one flat
(units x params) tensor, as the reference did:
- rows mode: each row is a unit (an F cell, an F gate vector) with its own step
  counter; masked-out units are left off the list, so their weights, moments
  and counter don't change;
- blocks mode: one view per module (a contiguous block of rows) with its own
  counter; a per-module learning rate is applied by one kernel call per module.
Standard Adam: beta (0.9, 0.999), eps 1e-8, no weight decay, bias correction.
"""
from __future__ import annotations

import numpy as np
import torch

from .cells import FlatParams


class BatchedAdam:
    def __init__(self, fp: FlatParams, blocks: int | None = None, b1=0.9, b2=0.999, eps=1e-8):
        self.fp = fp
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = torch.zeros_like(fp.data)
        self.v = torch.zeros_like(fp.data)
        n_units = fp.U if blocks is None else blocks

        def views(t):
            return list(t.view(n_units, -1).unbind(0))

        self.p_views, self.g_views = views(fp.data), views(fp.grad)
        self.m_views, self.v_views = views(self.m), views(self.v)
        self.steps = [torch.zeros((), dtype=torch.float32, device=fp.data.device) for _ in range(n_units)]
        self.n_units = n_units

    @torch.no_grad()
    def step(self, lr, mask=None) -> None:
        """lr: a float, or a (units,) tensor (one kernel call per unit, for per-module rates).
        mask: (units,) bool numpy array or CPU tensor, or None (all units step)."""
        if mask is None:
            sel = range(self.n_units)
        else:
            sel = np.flatnonzero(np.asarray(mask))
            if len(sel) == 0:
                return
        if torch.is_tensor(lr) and lr.dim() == 1:
            for i in sel:
                self._call([i], lr[i:i + 1].to(torch.float32).squeeze(0))
        else:
            self._call(sel, float(lr))

    def _call(self, sel, lr) -> None:
        p = [self.p_views[i] for i in sel]
        g = [self.g_views[i] for i in sel]
        m = [self.m_views[i] for i in sel]
        v = [self.v_views[i] for i in sel]
        s = [self.steps[i] for i in sel]
        torch._foreach_add_(s, 1.0)
        torch._fused_adam_(p, g, m, v, [], s, lr=lr, beta1=self.b1, beta2=self.b2, weight_decay=0.0,
                           eps=self.eps, amsgrad=False, maximize=False)

    def counts(self) -> torch.Tensor:
        return torch.stack(self.steps)

    def state_dict(self) -> dict:
        return {"m": self.m, "v": self.v, "steps": torch.stack(self.steps)}

    @torch.no_grad()
    def load_state_dict(self, s: dict) -> None:
        self.m.copy_(s["m"])
        self.v.copy_(s["v"])
        for st, val in zip(self.steps, s["steps"].unbind(0)):
            st.copy_(val)
