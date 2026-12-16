"""V critics and A actors: recurrent cells trained by PPO on the drive R (spec 4.11).

PPO here is a learning rule inside the module: its reinforcement is R, made
by the core from the module's own prediction errors. Nothing in it comes from
the game.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import Config
from .adam import BatchedAdam
from .cells import (FlatParams, axon_matrices, clip_rows_, gate_params, gate_values,
                    gru_forward, gru_layout)


class VARole:
    """One role (V or A): n cells per module, each reading 136 string slots through its gates."""

    def __init__(self, cfg: Config, n_modules: int, n_cells: int, n_out: int, idx: torch.Tensor,
                 reg: torch.Tensor, L: int, device, init_gen: torch.Generator):
        self.cfg = cfg
        self.I, self.n, self.n_out = n_modules, n_cells, n_out
        self.U = n_modules * n_cells
        self.n_in = idx.shape[-1]
        self.device = device
        offs = (torch.arange(n_modules) * L).view(-1, 1, 1)
        self.flat_idx = (idx + offs).to(device)                                # (I, n, 136)
        self.reg = reg.to(device)                                              # region code per edge
        self.params = FlatParams(self.U, gru_layout(self.n_in, cfg.hidden, n_out), device)
        with torch.no_grad():
            self.params.data.copy_(self.params.init_uniform(init_gen).to(device))
        self.R_ax = axon_matrices(self.U, cfg.hidden, cfg.axon, init_gen).to(device)
        self.gates = gate_params(self.U, self.n_in, cfg.gate_init, device)
        b = (cfg.adam_b1, cfg.adam_b2, cfg.adam_eps)
        self.opt = BatchedAdam(self.params, n_modules, *b)          # one view per module
        self.opt_gate = BatchedAdam(self.gates, n_modules, *b)
        self.h = torch.zeros(self.U, 1, cfg.hidden, device=device)

    @torch.no_grad()
    def gather(self, read: torch.Tensor, inhibition: torch.Tensor, region_means: torch.Tensor) -> torch.Tensor:
        """Gather from the read buffer and subtract I x the region mean on com edges (4.8).
        Returns the ungated inputs (U, 136), which are what PPO stores."""
        x = read.reshape(-1)[self.flat_idx]                                    # (I, n, 136)
        means = torch.cat([torch.zeros_like(region_means[:, :1]), region_means], dim=1)   # (I, 4)
        sub = torch.gather(means.unsqueeze(1).expand(-1, self.n, -1), 2, self.reg)
        x = x - inhibition.view(-1, 1, 1) * sub
        return x.reshape(self.U, self.n_in)

    @torch.no_grad()
    def tick(self, x: torch.Tensor, homeo_a: torch.Tensor, homeo_c: torch.Tensor):
        """One step from the current hidden state. Returns (h', head (U, n_out), axon (U, 16))."""
        g = gate_values(self.gates.view("gamma"), self.cfg.gate_floor)
        h_new, out = gru_forward(self.params, (g * x).unsqueeze(1), self.h)
        axon = homeo_a * torch.bmm(h_new, self.R_ax).squeeze(1) + homeo_c
        return h_new, out.squeeze(1), axon

    def recompute(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """PPO: one step from stored ungated inputs (U, B, 136) and hidden states (U, B, 100)."""
        g = gate_values(self.gates.view("gamma"), self.cfg.gate_floor).unsqueeze(1)
        _, out = gru_forward(self.params, g * x, h)
        return out                                                             # (U, B, n_out)

    def state_dict(self) -> dict:
        return {"params": self.params.data, "gamma": self.gates.data, "R_ax": self.R_ax,
                "h": self.h, "opt": self.opt.state_dict(), "opt_gate": self.opt_gate.state_dict()}

    @torch.no_grad()
    def load_state_dict(self, s: dict) -> None:
        self.params.data.copy_(s["params"])
        self.gates.data.copy_(s["gamma"])
        self.R_ax.copy_(s["R_ax"])
        self.h = s["h"].clone()
        self.opt.load_state_dict(s["opt"])
        self.opt_gate.load_state_dict(s["opt_gate"])


class Rollout:
    """128 steps per module. Large tensors on the device, scalars on the CPU."""

    def __init__(self, cfg: Config, V: VARole, A: VARole, device):
        n = cfg.rollout
        self.n = n
        I = V.I
        self.xV = torch.zeros(n, V.U, V.n_in, device=device)
        self.xA = torch.zeros(n, A.U, A.n_in, device=device)
        self.hV = torch.zeros(n, V.U, cfg.hidden, device=device)
        self.hA = torch.zeros(n, A.U, cfg.hidden, device=device)
        self.a = np.zeros((n, I), np.int64)
        self.logp = np.zeros((n, I), np.float64)
        self.vbar = np.zeros((n, I), np.float64)
        self.temp = np.zeros((n, I), np.float64)
        self.r = np.zeros((n, I), np.float64)
        self.fid = np.zeros(n, np.int64)
        self.size = 0                      # steps with their reinforcement stored

    @property
    def full(self) -> bool:
        return self.size >= self.n

    def keep(self, xV, xA, hV, hA, a, logp, vbar, temp, fid) -> None:
        k = self.size
        self.xV[k] = xV
        self.xA[k] = xA
        self.hV[k] = hV
        self.hA[k] = hA
        self.a[k], self.logp[k], self.vbar[k], self.temp[k] = a, logp, vbar, temp
        self.fid[k] = fid

    def reward(self, r: np.ndarray) -> None:
        self.r[self.size] = r
        self.size += 1

    def clear(self) -> None:
        self.size = 0

    def state_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("xV", "xA", "hV", "hA")}
        d.update({k: torch.from_numpy(getattr(self, k).copy()) for k in ("a", "logp", "vbar", "temp", "r", "fid")})
        d["size"] = self.size
        return d

    def load_state_dict(self, s: dict) -> None:
        for k in ("xV", "xA", "hV", "hA"):
            getattr(self, k).copy_(s[k])
        for k in ("a", "logp", "vbar", "temp", "r", "fid"):
            setattr(self, k, s[k].cpu().numpy().copy())
        self.size = int(s["size"])


def gae(cfg: Config, roll: Rollout, boot_vbar: np.ndarray):
    """No terminal states. Returns (advantages, return targets), each (n, I) float64."""
    n = roll.n
    adv = np.zeros_like(roll.r)
    last = np.zeros(roll.r.shape[1])
    for i in reversed(range(n)):
        nv = boot_vbar if i == n - 1 else roll.vbar[i + 1]
        delta = roll.r[i] + cfg.gamma * nv - roll.vbar[i]
        last = delta + cfg.gamma * cfg.gae_lambda * last
        adv[i] = last
    return adv, adv + roll.vbar


def ppo_update(cfg: Config, V: VARole, A: VARole, roll: Rollout, adv: np.ndarray, ret: np.ndarray,
               gen: torch.Generator) -> dict:
    """4 epochs x 4 minibatches of 32; one permutation per epoch serves all modules."""
    dev = V.device
    I = V.I
    n, mb = roll.n, cfg.ppo_minibatch
    adv_t = torch.as_tensor(adv.T, dtype=torch.float32, device=dev)           # (I, n)
    ret_t = torch.as_tensor(ret.T, dtype=torch.float32, device=dev)
    a_t = torch.as_tensor(roll.a.T, device=dev)
    old_t = torch.as_tensor(roll.logp.T, dtype=torch.float32, device=dev)
    temp_t = torch.as_tensor(roll.temp.T, dtype=torch.float32, device=dev)
    acc = torch.zeros(4, device=dev)
    ratio0 = None
    k_total = 0
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n, generator=gen, device=dev)
        for k in range(n // mb):
            idx = perm[k * mb:(k + 1) * mb]
            v = V.recompute(roll.xV[idx].transpose(0, 1), roll.hV[idx].transpose(0, 1))   # (UV, mb, 1)
            v = v.view(I, V.n, mb)
            R_hat = ret_t[:, idx]
            L_V = (0.5 * (v - R_hat.unsqueeze(1)) ** 2).mean(dim=2).sum()       # per V cell, summed

            logits = A.recompute(roll.xA[idx].transpose(0, 1), roll.hA[idx].transpose(0, 1))
            z = logits.view(I, A.n, mb, cfg.n_buttons).mean(dim=1)              # the mean vote
            logp = torch.log_softmax(z / temp_t[:, idx].unsqueeze(2), dim=2)
            lpa = logp.gather(2, a_t[:, idx].unsqueeze(2)).squeeze(2)
            ratio = torch.exp(lpa - old_t[:, idx])
            A_hat = adv_t[:, idx]
            A_n = (A_hat - A_hat.mean(dim=1, keepdim=True)) / (A_hat.std(dim=1, keepdim=True) + 1e-8)
            surr = torch.minimum(ratio * A_n, torch.clamp(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * A_n)
            L_pi = -surr.mean(dim=1)                                            # (I,)
            H = -(logp.exp() * logp).sum(dim=2).mean(dim=1)                     # tempered vote entropy
            gate_cost = cfg.gate_cost * (torch.sigmoid(V.gates.view("gamma")).mean(dim=1).sum()
                                         + torch.sigmoid(A.gates.view("gamma")).mean(dim=1).sum())
            loss = (L_pi - cfg.entropy_coef * H).sum() + cfg.value_coef * L_V + gate_cost

            for fp in (V.params, A.params, V.gates, A.gates):
                fp.zero_grad()
            loss.backward()
            with torch.no_grad():
                clip_rows_(V.params.grad, cfg.max_cell_norm)                    # per cell; gates unclipped
                clip_rows_(A.params.grad, cfg.max_cell_norm)
                V.opt.step(cfg.va_lr)
                A.opt.step(cfg.va_lr)
                V.opt_gate.step(cfg.va_lr * cfg.gate_lr_mult)
                A.opt_gate.step(cfg.va_lr * cfg.gate_lr_mult)
                if k_total == 0:
                    ratio0 = (ratio - 1).abs().max()                 # must be ~0: same weights as acting
                acc += torch.stack([L_pi.mean(), L_V / I, H.mean(),
                                    ((ratio - 1).abs() > cfg.ppo_clip).float().mean()])
            k_total += 1
    vals = (acc / k_total).tolist()
    return {"pi": vals[0], "v": vals[1], "H": vals[2], "clipfrac": vals[3], "ratio0": float(ratio0)}
