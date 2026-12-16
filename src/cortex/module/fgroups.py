"""F groups: 16 groups of 5 recurrent predictors of the gain-controlled drivers (spec 4.7).

The 5 members of a group share one index table and one gate vector, and
differ only by their initial weights and their bootstrap masks (N40). Each
cell's loss reaches only that cell and its group's gates (N18). F trains one
step at a time; its hidden state is detached after every step.
"""
from __future__ import annotations

import torch

from ..config import Config
from .adam import BatchedAdam
from .cells import FlatParams, axon_matrices, gate_params, gate_values, gru_forward, gru_layout


class FGroups:
    def __init__(self, cfg: Config, n_modules: int, f_idx: torch.Tensor, device, init_gen: torch.Generator):
        self.cfg = cfg
        self.I = I = n_modules
        self.G, self.K, self.D = cfg.f_groups, cfg.f_group_size, cfg.f_drivers
        self.C = self.G * self.K                                   # 80 cells per module
        self.n_in = self.D + cfg.n_buttons                         # 67
        self.device = device
        self.idx = f_idx.to(device)                                # (I, 16, 64), relative to the drivers
        self.params = FlatParams(I * self.C, gru_layout(self.n_in, cfg.hidden, 2 * self.D), device)
        with torch.no_grad():
            self.params.data.copy_(self.params.init_uniform(init_gen).to(device))
        self.R_ax = axon_matrices(I * self.C, cfg.hidden, cfg.axon, init_gen).to(device)
        self.gates = gate_params(I * self.G, self.n_in, cfg.gate_init, device)
        b = (cfg.adam_b1, cfg.adam_b2, cfg.adam_eps)
        self.opt = BatchedAdam(self.params, None, *b)              # per-cell step counters
        self.opt_gate = BatchedAdam(self.gates, None, *b)          # per-group step counters
        self.h = torch.zeros(I * self.C, 1, cfg.hidden, device=device)
        # gain control (A1)
        self.n_gain = 0
        self.mean_raw = None
        self.var_raw = None

    # --------------------------------------------------------- gain control
    @torch.no_grad()
    def _adapt(self, D_t: torch.Tensor):
        """Update the lagging mean and spread with D_t, then return (mean, floored spread)."""
        c = self.cfg
        beta = 1.0 - 1.0 / c.f_gain_tau
        if self.mean_raw is None:
            self.mean_raw = torch.zeros_like(D_t)
            self.var_raw = torch.zeros_like(D_t)
        self.n_gain += 1
        bc = 1.0 - beta ** self.n_gain
        self.mean_raw.mul_(beta).add_(D_t, alpha=1.0 - beta)
        mean = self.mean_raw / bc
        self.var_raw.mul_(beta).add_((D_t - mean) ** 2, alpha=1.0 - beta)
        spread = torch.sqrt(self.var_raw / bc)
        med = spread.median(dim=1).values                          # lower middle value, unfloored spreads
        floor = torch.clamp(c.f_gain_floor_rel * med, min=c.f_gain_floor_abs)
        return mean, torch.maximum(spread, floor.unsqueeze(1))

    def _normalise(self, D: torch.Tensor, mean, spread) -> torch.Tensor:
        c = self.cfg
        return torch.clamp((D - mean) / spread, -c.f_gain_clip, c.f_gain_clip)

    def _group_take(self, Z: torch.Tensor) -> torch.Tensor:
        """(I, 3424) -> each cell's 64 entries (I*80, 64); members share the group's table."""
        g = torch.gather(Z.unsqueeze(1).expand(-1, self.G, -1), 2, self.idx)          # (I, 16, 64)
        return g.unsqueeze(2).expand(-1, -1, self.K, -1).reshape(self.I * self.C, self.D)

    # ---------------------------------------------------------------- learn
    def learn(self, t: int, D_t: torch.Tensor, D_next: torch.Tensor, a_t: torch.Tensor,
              mask_gen: torch.Generator, homeo_a: torch.Tensor, homeo_c: torch.Tensor,
              learning: bool = True) -> dict:
        """4.13 step 9. Inputs are taken directly (D_t from act(t), a_t), not from the string."""
        c, I = self.cfg, self.I
        if c.f_gain:
            mean, spread = self._adapt(D_t)
            Z_t = self._normalise(D_t, mean, spread)
            Z_next = self._normalise(D_next, mean, spread)
        else:
            Z_t, Z_next = D_t, D_next
        x = self._group_take(Z_t)                                                   # (I*80, 64)
        onehot = torch.nn.functional.one_hot(a_t, c.n_buttons).to(x.dtype)          # (I, 3)
        x = torch.cat([x, onehot.repeat_interleave(self.C, dim=0)], dim=1)          # (I*80, 67)
        y = self._group_take(Z_next).detach()                                       # target, detached

        mask_cpu = torch.rand(I * self.C, generator=mask_gen) < c.f_bootstrap_p      # module-then-cell order
        mask = mask_cpu.to(self.device, non_blocking=True)
        gamma = self.gates.view("gamma")

        with torch.set_grad_enabled(learning):
            g = gate_values(gamma, c.gate_floor).repeat_interleave(self.K, dim=0)     # (I*80, 67)
            u = (g * x).unsqueeze(1)
            h_new, out = gru_forward(self.params, u, self.h)
            out = out.squeeze(1)
            mu = out[:, :self.D]
            logvar = torch.clamp(out[:, self.D:], c.f_logvar_min, c.f_logvar_max)      # hard clamp
            sq = (mu - y) ** 2
            if t < c.f_variance_warmup:
                loss_cell = sq.mean(dim=1)
            else:
                loss_cell = (0.5 * (logvar + sq * torch.exp(-logvar))).mean(dim=1)
            if learning:
                gate_cost = c.gate_cost * torch.sigmoid(gamma).mean(dim=1).sum()
                total = (loss_cell * mask.to(loss_cell.dtype)).sum() + gate_cost
                self.params.zero_grad()
                self.gates.zero_grad()
                total.backward()

        with torch.no_grad():
            if learning:
                self.opt.step(c.f_lr, mask=mask_cpu)
                gmask = mask_cpu.view(I * self.G, self.K).any(dim=1)
                self.opt_gate.step(c.f_lr * c.gate_lr_mult, mask=gmask)
            mu, logvar, h_new = mu.detach(), logvar.detach(), h_new.detach()
            err = sq.detach().mean(dim=1).view(I, self.C).mean(dim=1)           # F's error, all 80 cells
            axon = homeo_a * torch.bmm(h_new, self.R_ax).squeeze(1) + homeo_c
            self.h = h_new
        return {"mu": mu.view(I, self.C, self.D), "logvar": logvar.view(I, self.C, self.D),
                "err": err, "axon": axon, "loss": loss_cell.detach().view(I, self.C).mean(dim=1)}

    # ----------------------------------------------------------------- state
    def state_dict(self) -> dict:
        return {"params": self.params.data, "gamma": self.gates.data,
                "R_ax": self.R_ax, "h": self.h, "opt": self.opt.state_dict(),
                "opt_gate": self.opt_gate.state_dict(), "n_gain": self.n_gain,
                "mean_raw": self.mean_raw, "var_raw": self.var_raw}

    @torch.no_grad()
    def load_state_dict(self, s: dict) -> None:
        self.params.data.copy_(s["params"])
        self.gates.data.copy_(s["gamma"])
        self.R_ax.copy_(s["R_ax"])
        self.h = s["h"].clone()
        self.opt.load_state_dict(s["opt"])
        self.opt_gate.load_state_dict(s["opt_gate"])
        self.n_gain = int(s["n_gain"])
        self.mean_raw = None if s["mean_raw"] is None else s["mean_raw"].clone()
        self.var_raw = None if s["var_raw"] is None else s["var_raw"].clone()
