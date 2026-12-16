"""The core: fixed rules with no weights that make the drive R and the chemicals (spec 4.8).

All state is per module, in float64. Every running statistic updates from
step 1; only bore (t < 5,500) and TEMP (t < 150) are gated by warm-ups.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import Config


class Normaliser:
    """N(alpha): delta = x - m; m += (1 - alpha) delta; v = alpha v + (1 - alpha) delta^2;
    z = clip((x - m) / max(sqrt v, eps), -clip, clip) with the updated m."""

    def __init__(self, n: int, m0=0.0, v0=1.0):
        self.m = np.full(n, m0, dtype=np.float64)
        self.v = np.full(n, v0, dtype=np.float64)

    def __call__(self, x: np.ndarray, alpha, eps: float, clip: float) -> np.ndarray:
        d = x - self.m
        self.m = self.m + (1.0 - alpha) * d
        self.v = alpha * self.v + (1.0 - alpha) * d * d
        return np.clip((x - self.m) / np.maximum(np.sqrt(self.v), eps), -clip, clip)


def erv(mu: torch.Tensor, logvar: torch.Tensor, groups: int) -> torch.Tensor:
    """Curiosity raw (4.8): per group and target entry, the members' unbiased variance of mu
    divided by their mean sigma (+1e-8); mean over entries, then over groups. Mixed units kept (N23)."""
    I, C, D = mu.shape
    m = mu.to(torch.float64).view(I, groups, C // groups, D)
    sigma = torch.exp(0.5 * logvar.to(torch.float64)).view(I, groups, C // groups, D)
    dis = m.var(dim=2, unbiased=True)
    S = sigma.mean(dim=2)
    return (dis / (S + 1e-8)).mean(dim=2).mean(dim=1)                      # (I,)


class Core:
    def __init__(self, cfg: Config, n_modules: int, n_com: int, region_sizes: tuple):
        self.cfg = cfg
        I = n_modules
        self.I = I
        self.norm = Normaliser(I)
        self.bore_f = np.zeros(I)
        self.bore_s = np.zeros(I)
        self.temp = np.ones(I)
        self.zf = Normaliser(I)
        self.strain = np.zeros(I)
        self.slow = Normaliser(I)
        self.slow_n = 0                                   # number of earlier steps
        self.prev_R = np.zeros(I)
        self.prev_vbar = np.zeros(I)
        self.steps = 0
        # regime and inhibition
        self.reg_m = np.zeros((I, n_com))
        self.reg_v = np.zeros((I, n_com))
        self.p_m = np.zeros(I)
        self.p_v = np.zeros(I)
        self.inhibition = np.zeros(I)
        self.region_sizes = region_sizes                  # (F com, V com, A com)
        self.region_means = np.zeros((I, 3))
        self.chi2 = np.zeros(I)

    def step(self, t: int, raw: np.ndarray, e: np.ndarray, vbar_t: np.ndarray, ach: np.ndarray,
             com: np.ndarray) -> tuple:
        """4.13 step 10. Returns (chemicals (I, 8) float32, log dict)."""
        c = self.cfg
        first = self.steps == 0
        # curiosity
        norm = self.norm(raw, c.norm_alpha, c.norm_eps, c.reward_clip)
        self.bore_f = c.bore_fast * self.bore_f + (1.0 - c.bore_fast) * raw
        self.bore_s = c.bore_slow * self.bore_s + (1.0 - c.bore_slow) * raw
        if t >= c.bore_warmup:
            x = -c.bore_sensitivity * (self.bore_f - self.bore_s) / (self.bore_s + 1e-8)
            bore = 1.0 / (1.0 + np.exp(-x))
        else:
            bore = np.zeros(self.I)
        if t >= c.temp_warmup:
            self.temp = np.where(bore > 0.5, np.minimum(c.temp_max, c.temp_heat * self.temp),
                                 np.maximum(1.0, c.temp_cool * self.temp))
        C = norm - c.boredom_coef * bore
        # predictability
        z_f = self.zf(e, c.norm_alpha, c.norm_eps, c.reward_clip)
        s_t = 1.0 / (1.0 + np.exp(-z_f))
        rate = np.where(s_t > self.strain, c.strain_rise, c.strain_decay)
        self.strain = self.strain + rate * (s_t - self.strain)
        if first:
            self.slow.m = e.astype(np.float64).copy()
            self.slow.v = np.zeros(self.I)
            z_s = np.zeros(self.I)
        else:
            n = self.slow_n
            alpha = min(c.slow_p_alpha, n / (n + 1.0))
            z_s = self.slow(e, alpha, c.norm_eps, c.reward_clip)
        self.slow_n += 1
        P = -z_s
        lam = np.clip(c.balance_lambda + c.balance_kappa * (self.strain - bore), 0.0, 1.0)
        R = (1.0 - lam) * C + lam * P
        # DA: delta_{t-1}, one step late, 0 on the first step; nothing learns from it
        DA = np.zeros(self.I) if first else self.prev_R + c.gamma * vbar_t - self.prev_vbar
        self.prev_R = R.copy()
        self.prev_vbar = np.asarray(vbar_t, dtype=np.float64).copy()
        # regime and inhibition
        y = com.astype(np.float64)
        p = y.mean(axis=1)
        a = 1.0 - c.regime_alpha
        if first:
            self.reg_m, self.reg_v = y.copy(), np.zeros_like(y)
            self.p_m, self.p_v = p.copy(), np.zeros_like(p)
        else:
            d = y - self.reg_m
            self.reg_m = self.reg_m + a * d
            self.reg_v = c.regime_alpha * self.reg_v + a * d * d
            dp = p - self.p_m
            self.p_m = self.p_m + a * dp
            self.p_v = c.regime_alpha * self.p_v + a * dp * dp
        self.chi2 = self.p_v / np.maximum(self.reg_v.mean(axis=1), 1e-12)
        self.inhibition = np.clip(self.inhibition + c.inhibition_rate * (self.chi2 - c.chi_target), 0.0, 1.0)
        f, v, _ = self.region_sizes
        self.region_means = np.stack([y[:, :f].mean(1), y[:, f:f + v].mean(1), y[:, f + v:].mean(1)], axis=1)
        self.steps += 1

        chem = np.stack([R, norm, bore, self.temp, DA, ach, self.chi2, self.strain], axis=1).astype(np.float32)
        log = {"R": R, "C": C, "P": P, "lam": lam, "norm": norm, "raw": raw, "bore": bore,
               "temp": self.temp.copy(), "DA": DA, "chi2": self.chi2.copy(), "strain": self.strain.copy(),
               "inh": self.inhibition.copy(), "err": e, "zf": z_f}
        return chem, log

    def state_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if isinstance(v, (np.ndarray, int, float))}
        for name in ("norm", "zf", "slow"):
            n = getattr(self, name)
            d[name] = {"m": n.m.copy(), "v": n.v.copy()}
        d.pop("cfg", None)
        return d

    def load_state_dict(self, s: dict) -> None:
        for k, v in s.items():
            if k in ("norm", "zf", "slow"):
                getattr(self, k).m = np.array(v["m"], dtype=np.float64)
                getattr(self, k).v = np.array(v["v"], dtype=np.float64)
            elif isinstance(v, np.ndarray):
                setattr(self, k, v.copy())
            else:
                setattr(self, k, v)
