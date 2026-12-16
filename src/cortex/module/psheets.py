"""P sheets: three feedforward layers turning a frame into 3,424 drivers (spec 4.5, 4.6).

Each sheet has a live copy (learns) and a shadow copy (what the string and
every other part see). P never gets a gradient from F, V or A (N15), and each
sheet's gradient stays in that sheet (N16): P2 and P3 read the lower sheet's
shadow outputs, which carry no gradient.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as Fn

from ..config import Config
from .adam import BatchedAdam
from .cells import FlatParams, mlp_forward, mlp_layout
from .comstring import P_GRID, SIDE

PATCH, STRIDE = 12, 6
N_TERMS = 4                      # inverse, Var, Cov, outlook
T_INV, T_VAR, T_COV, T_OUT = range(N_TERMS)


def _block_index(n_out: int, n_in: int, span: int) -> torch.Tensor:
    """Cell (i, j) of the upper sheet reads lower cells (2i + u, 2j + v), u outer, v inner."""
    rows = []
    for i in range(n_out):
        for j in range(n_out):
            rows.append([(2 * i + u) * n_in + (2 * j + v) for u in range(span) for v in range(span)])
    return torch.tensor(rows, dtype=torch.long)


class FrameFIFO:
    """The last 4,096 transitions as 4,097 consecutive 8-bit frames (N31). Ids count pushes."""

    def __init__(self, n_modules: int, capacity_frames: int, device):
        self.cap = capacity_frames
        self.buf = torch.zeros(n_modules, capacity_frames, SIDE, SIDE, dtype=torch.uint8, device=device)
        self.count = 0

    def push(self, x: torch.Tensor) -> int:
        self.buf[:, self.count % self.cap] = torch.round(x * 255.0).to(torch.uint8)
        self.count += 1
        return self.count - 1

    @property
    def oldest(self) -> int:
        return max(0, self.count - self.cap)

    @property
    def size(self) -> int:
        return self.count - self.oldest

    def get(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (I, B) -> float frames (I, B, 84, 84)."""
        I = self.buf.shape[0]
        rows = torch.arange(I, device=self.buf.device).unsqueeze(1)
        return self.buf[rows, ids % self.cap].to(torch.float32) / 255.0


class OutlookTargets:
    """V's return targets handed to P at each PPO update, standardised per module (4.6)."""

    def __init__(self, cfg: Config, n_modules: int, device):
        self.cfg = cfg
        self.ids = np.full(cfg.outlook_ring, -1, dtype=np.int64)
        self.y = torch.zeros(n_modules, cfg.outlook_ring, device=device)
        self.pos = 0
        self.m = torch.zeros(n_modules, dtype=torch.float64, device=device)
        self.v = torch.ones(n_modules, dtype=torch.float64, device=device)
        self.started = False

    @torch.no_grad()
    def add(self, returns: torch.Tensor, frame_ids: np.ndarray) -> None:
        c = self.cfg
        r = 1.0 - c.outlook_target_ema ** returns.shape[1]
        R = returns.to(torch.float64)
        m_b = R.mean(dim=1)
        v_b = R.var(dim=1, unbiased=False)
        if not self.started:
            self.m = m_b.clone()
            self.v = v_b.clamp(min=1e-6)
            self.started = True
        else:                                   # update with the rollout first, then apply it
            self.v = (1.0 - r) * self.v + r * (v_b + (m_b - self.m) ** 2)
            self.m = (1.0 - r) * self.m + r * m_b
        sd = self.v.sqrt().clamp(min=c.outlook_std_floor)
        y = ((R - self.m[:, None]) / sd[:, None]).clamp(-c.outlook_clip, c.outlook_clip)
        n = returns.shape[1]
        slots = (self.pos + np.arange(n)) % c.outlook_ring
        self.ids[slots] = frame_ids
        self.y[:, torch.as_tensor(slots, device=self.y.device)] = y.to(torch.float32)
        self.pos = int((self.pos + n) % c.outlook_ring)

    def usable(self, fifo: FrameFIFO) -> np.ndarray:
        """Ring positions whose frames x_{t-1} and x_t are both still in the frame buffer."""
        ok = (self.ids >= 1) & (self.ids - 1 >= fifo.oldest)
        return np.nonzero(ok)[0]

    def state_dict(self) -> dict:
        return {"ids": torch.from_numpy(self.ids.copy()), "y": self.y, "pos": self.pos,
                "m": self.m, "v": self.v, "started": self.started}

    def load_state_dict(self, s: dict) -> None:
        self.ids = s["ids"].cpu().numpy().copy()
        self.y.copy_(s["y"])
        self.pos = int(s["pos"])
        self.m = s["m"].clone()
        self.v = s["v"].clone()
        self.started = bool(s["started"])


class PSheets:
    def __init__(self, cfg: Config, n_modules: int, device, init_gen: torch.Generator):
        self.cfg = cfg
        self.I = I = n_modules
        self.device = device
        self.grid = P_GRID
        self.cells = [g * g for g in P_GRID]                       # 169, 36, 9
        self.n_in = [PATCH * PATCH, 9 * cfg.axon, 4 * cfg.axon]     # 144, 144, 64
        self.head_in = [2 * c * cfg.axon for c in self.cells]       # 5408, 1152, 288
        self.p2_idx = _block_index(P_GRID[1], P_GRID[0], 3).to(device)   # (36, 9)
        self.p3_idx = _block_index(P_GRID[2], P_GRID[1], 2).to(device)   # (9, 4)

        # live cells: every cell of a sheet starts as a copy of one template drawn per module
        self.live, self.shadow = [], []
        for s in range(3):
            fp = FlatParams(I * self.cells[s], mlp_layout(self.n_in[s], cfg.p_hidden, cfg.axon), device)
            tmpl = fp.init_uniform(init_gen, units=I)                               # (I, N)
            block = tmpl.unsqueeze(1).expand(I, self.cells[s], fp.N).reshape(I * self.cells[s], fp.N)
            with torch.no_grad():
                fp.data.copy_(block.to(device))
            self.live.append(fp)
            self.shadow.append(fp.data.detach().clone())
        # sheet-wide inverse heads
        self.inv = []
        for s in range(3):
            fp = FlatParams(I, mlp_layout(self.head_in[s], cfg.p_head_hidden, cfg.n_buttons), device)
            with torch.no_grad():
                fp.data.copy_(fp.init_uniform(init_gen).to(device))
            self.inv.append(fp)
        self.out = None                      # outlook heads: built last, from their own generator

        b = (cfg.adam_b1, cfg.adam_b2, cfg.adam_eps)
        self.opt_cells = [BatchedAdam(fp, I, *b) for fp in self.live]     # one view per module
        self.opt_inv = [BatchedAdam(fp, I, *b) for fp in self.inv]
        self.opt_out = None

        f64 = dict(dtype=torch.float64, device=device)
        self.term_ema = torch.zeros(I, 3, N_TERMS, **f64)
        self.term_started = [[False] * N_TERMS for _ in range(3)]
        self.cp_fast = torch.zeros(I, 3, **f64)
        self.cp_slow = torch.zeros(I, 3, **f64)
        self.cp_started = False
        self.m = torch.ones(I, 3, **f64)                # critical-period multipliers m_s
        self.ach = torch.zeros(I, 3, **f64)

        self.fifo = FrameFIFO(I, cfg.p_fifo + 1, device)
        self.targets = OutlookTargets(cfg, I, device)
        self.last_D = torch.zeros(I, sum(self.cells) * cfg.axon, device=device)

    def init_outlook(self, gen: torch.Generator) -> None:
        """The outlook heads, from their own generator, created after everything else (4.6, N32)."""
        c = self.cfg
        self.out = []
        for s in range(3):
            fp = FlatParams(self.I, mlp_layout(self.head_in[s], c.p_head_hidden, 1), self.device)
            with torch.no_grad():
                fp.data.copy_(fp.init_uniform(gen).to(self.device))
            self.out.append(fp)
        self.opt_out = [BatchedAdam(fp, self.I, c.adam_b1, c.adam_b2, c.adam_eps) for fp in self.out]

    # ------------------------------------------------------------ plumbing
    def _patches(self, frames: torch.Tensor) -> torch.Tensor:
        """(I, B, 84, 84) -> P1 inputs (I*169, B, 144): a strided window view of the frame."""
        I, B = frames.shape[:2]
        p = frames.unfold(2, PATCH, STRIDE).unfold(3, PATCH, STRIDE)          # (I, B, 13, 13, 12, 12)
        return p.permute(0, 2, 3, 1, 4, 5).reshape(I * self.cells[0], B, PATCH * PATCH)

    def _upper_in(self, lower: torch.Tensor, sheet: int) -> torch.Tensor:
        """Lower sheet's outputs (I*n_lower, B, 16) -> upper sheet's inputs."""
        idx = self.p2_idx if sheet == 1 else self.p3_idx
        n_low = self.cells[sheet - 1]
        B = lower.shape[1]
        o = lower.view(self.I, n_low, B, self.cfg.axon)[:, idx]                 # (I, n_up, k, B, 16)
        return o.permute(0, 1, 3, 2, 4).reshape(self.I * self.cells[sheet], B, -1)

    def _drivers(self, o1, o2, o3) -> torch.Tensor:
        """Sheet outputs at one frame (I*n, 1, 16) -> D (I, 3424): P1 cells row-major x 16, then P2, P3."""
        return torch.cat([o.reshape(self.I, -1) for o in (o1, o2, o3)], dim=1)

    def _split_D(self, D: torch.Tensor, sheet: int) -> torch.Tensor:
        """A sheet's part of a driver vector, as (I*n, 1, 16)."""
        a = self.cfg.axon
        start = sum(self.cells[:sheet]) * a
        n = self.cells[sheet]
        return D[:, start:start + n * a].reshape(self.I * n, 1, a)

    # ----------------------------------------------------------------- act
    @torch.no_grad()
    def act_pass(self, retina: torch.Tensor) -> torch.Tensor:
        """Shadow pass on the published frame: P1 -> P2 -> P3 -> D_t (I, 3424)."""
        frames = retina.view(self.I, 1, SIDE, SIDE)
        o1 = mlp_forward(self.live[0], self._patches(frames), self.shadow[0])
        o2 = mlp_forward(self.live[1], self._upper_in(o1, 1), self.shadow[1])
        o3 = mlp_forward(self.live[2], self._upper_in(o2, 2), self.shadow[2])
        return self._drivers(o1, o2, o3)

    # --------------------------------------------------------------- learn
    def learn(self, t: int, x_t: torch.Tensor, x_next: torch.Tensor, a_t: torch.Tensor,
              D_t: torch.Tensor, replay_gen: torch.Generator, outlook_gen: torch.Generator,
              learning: bool = True):
        """4.13 step 8. Returns (D_{t+1}, metrics dict of (I, 3) tensors or None)."""
        c, I = self.cfg, self.I
        if not learning:
            D_next = self.act_pass(x_next.reshape(I, -1))
            self._log_outlook(D_t)
            self.last_D = D_t
            return D_next, None

        # replay batches; the new frame is pushed before the minibatch is drawn
        self.fifo.push(x_next)
        extra = []
        n_trans = self.fifo.size - 1
        use_vic = n_trans >= c.vicreg_pairs
        if use_vic:
            first = torch.randint(0, n_trans, (I, c.vicreg_pairs), generator=replay_gen,
                                  device=self.device) + self.fifo.oldest
            extra.append(self.fifo.get(torch.cat([first, first + 1], dim=1)))   # 128 frames
        use_out = False
        if c.outlook and self.out is not None:
            usable = self.targets.usable(self.fifo)
            if len(usable) >= c.outlook_batch:
                use_out = True
                pick = usable[torch.randint(len(usable), (c.outlook_batch,), generator=outlook_gen).numpy()]
                ids = torch.as_tensor(self.targets.ids[pick], device=self.device)
                y_out = self.targets.y[:, torch.as_tensor(pick, device=self.device)]       # (I, 32)
                both = torch.cat([ids - 1, ids]).unsqueeze(0).expand(I, -1)
                extra.append(self.fifo.get(both))                                        # prev 32, cur 32

        # shadow pipeline (no gradient), on [x_{t+1}, replay frames], before the shadow update
        sh_frames = torch.cat([x_next.unsqueeze(1)] + extra, dim=1)
        with torch.no_grad():
            s1 = mlp_forward(self.live[0], self._patches(sh_frames), self.shadow[0])
            s2 = mlp_forward(self.live[1], self._upper_in(s1, 1), self.shadow[1])
            s3 = mlp_forward(self.live[2], self._upper_in(s2[:, :1], 2), self.shadow[2])
            D_next = self._drivers(s1[:, :1], s2[:, :1], s3)
            in2 = self._upper_in(torch.cat([self._split_D(D_t, 0), s1], dim=1), 1)
            in3 = self._upper_in(torch.cat([self._split_D(D_t, 1), s2], dim=1), 2)
        live_frames = torch.cat([x_t.unsqueeze(1), sh_frames], dim=1)
        in1 = self._patches(live_frames)

        # live pipeline: column 0 = t, 1 = t+1, then 128 VICReg frames, then 32 + 32 outlook frames
        outs = [mlp_forward(self.live[0], in1), mlp_forward(self.live[1], in2), mlp_forward(self.live[2], in3)]
        v0 = 2
        o0 = v0 + (2 * c.vicreg_pairs if use_vic else 0)
        nb = c.outlook_batch
        total = 0.0
        raw = torch.zeros(I, 3, N_TERMS, device=self.device)
        for s in range(3):
            n = self.cells[s]
            o = outs[s].view(I, n, -1, c.axon)
            inv_in = torch.cat([o[:, :, 0].reshape(I, -1), o[:, :, 1].reshape(I, -1)], dim=1)
            logits = mlp_forward(self.inv[s], inv_in.unsqueeze(1)).squeeze(1)              # (I, 3)
            terms = {T_INV: Fn.cross_entropy(logits, a_t, reduction="none")}
            if use_vic:
                z = o[:, :, v0:v0 + 2 * c.vicreg_pairs]                                     # (I, n, 128, 16)
                zc = z - z.mean(dim=2, keepdim=True)
                nf = z.shape[2]
                var = (zc * zc).sum(dim=2) / (nf - 1)
                terms[T_VAR] = torch.relu(1.0 - torch.sqrt(var + c.vicreg_eps)).mean(dim=(1, 2))
                cov = zc.transpose(2, 3) @ zc / (nf - 1)                                    # (I, n, 16, 16)
                off = (cov * cov).sum(dim=(2, 3)) - (torch.diagonal(cov, dim1=2, dim2=3) ** 2).sum(dim=2)
                terms[T_COV] = (off / (c.axon * (c.axon - 1))).mean(dim=1)
            if use_out:
                prev = o[:, :, o0:o0 + nb].permute(0, 2, 1, 3).reshape(I, nb, -1)
                cur = o[:, :, o0 + nb:o0 + 2 * nb].permute(0, 2, 1, 3).reshape(I, nb, -1)
                pred = mlp_forward(self.out[s], torch.cat([prev, cur], dim=2)).squeeze(2)    # (I, 32)
                terms[T_OUT] = ((pred - y_out) ** 2).mean(dim=1)
            for k, val in terms.items():
                raw[:, s, k] = val.detach()
                total = total + (val / self._divisor(s, k, val.detach())).sum()

        for fp in self.live + self.inv + (self.out or []):
            fp.zero_grad()
        total.backward()
        with torch.no_grad():
            for s in range(3):
                lr = c.p_lr * self.m[:, s]                       # (I,): one kernel call per module
                self.opt_cells[s].step(lr)
                self.opt_inv[s].step(lr)
                if use_out:
                    self.opt_out[s].step(lr)            # its counter starts at its first step
            self._critical_period(t, raw[:, :, T_INV].to(torch.float64))
            for s in range(3):
                self.shadow[s].lerp_(self.live[s].data, 1.0 - c.shadow_tau)
            out_log = self._log_outlook(D_t)
        self.last_D = D_t
        metrics = {"ce": raw[:, :, T_INV], "var": raw[:, :, T_VAR], "cov": raw[:, :, T_COV],
                   "out_mse": raw[:, :, T_OUT], "m": self.m.float(), "ach": self.ach.float(),
                   "outlook": out_log}
        return D_next, metrics

    def _divisor(self, s: int, k: int, value: torch.Tensor) -> torch.Tensor:
        """Each term / its own running mean: EMA updated first, set by the first value;
        the divisor is floored at 1e-4, the stored EMA is not; no gradient."""
        c = self.cfg
        v = value.to(torch.float64)
        if not self.term_started[s][k]:
            self.term_ema[:, s, k] = v
            self.term_started[s][k] = True
        else:
            self.term_ema[:, s, k] = c.term_ema * self.term_ema[:, s, k] + (1.0 - c.term_ema) * v
        return self.term_ema[:, s, k].clamp(min=c.term_floor).to(torch.float32)

    def _critical_period(self, t: int, ce: torch.Tensor) -> None:
        """ACh and the critical-period multiplier per (module, sheet) (4.5, A2)."""
        c = self.cfg
        if not self.cp_started:
            self.cp_fast = ce.clone()
            self.cp_slow = ce.clone()
            self.cp_started = True
        else:
            self.cp_fast = c.ach_fast * self.cp_fast + (1.0 - c.ach_fast) * ce
            self.cp_slow = c.ach_slow * self.cp_slow + (1.0 - c.ach_slow) * ce
        f, s = self.cp_fast, self.cp_slow
        self.ach = (f - s) / s.clamp(min=1e-8)
        m_old = self.m.clone()
        jump = self.ach > c.cp_jump
        mature = (s < c.cp_mature_frac * math.log(c.n_buttons)) | (t >= c.cp_force_after)
        not_improving = (s - f) / s < c.cp_improve
        parent_ok = torch.ones_like(jump)
        parent_ok[:, 1:] = m_old[:, :2] <= c.cp_parent_max
        close = ~jump & mature & not_improving & parent_ok
        self.m = torch.where(jump, torch.clamp(c.cp_open * m_old, max=1.0),
                             torch.where(close, torch.clamp(c.cp_close * m_old, min=c.cp_min), m_old))

    @torch.no_grad()
    def _log_outlook(self, D_t: torch.Tensor) -> torch.Tensor:
        """Harness only: each sheet's outlook on the last two published driver vectors."""
        out = torch.zeros(self.I, 3, device=self.device)
        if self.out is None:
            return out
        for s in range(3):
            prev = self._split_D(self.last_D, s).reshape(self.I, -1)
            cur = self._split_D(D_t, s).reshape(self.I, -1)
            out[:, s] = mlp_forward(self.out[s], torch.cat([prev, cur], dim=1).unsqueeze(1)).reshape(self.I)
        return out

    def ach_chemical(self) -> torch.Tensor:
        return self.ach.mean(dim=1)

    # ------------------------------------------------------------- state
    def state_dict(self) -> dict:
        return {
            "live": [fp.data.detach() for fp in self.live], "shadow": self.shadow,
            "inv": [fp.data.detach() for fp in self.inv],
            "out": [fp.data.detach() for fp in self.out] if self.out else None,
            "opt_cells": [o.state_dict() for o in self.opt_cells],
            "opt_inv": [o.state_dict() for o in self.opt_inv],
            "opt_out": [o.state_dict() for o in self.opt_out] if self.opt_out else None,
            "term_ema": self.term_ema, "term_started": self.term_started,
            "cp_fast": self.cp_fast, "cp_slow": self.cp_slow, "cp_started": self.cp_started,
            "m": self.m, "ach": self.ach,
            "fifo_buf": self.fifo.buf, "fifo_count": self.fifo.count,
            "targets": self.targets.state_dict(), "last_D": self.last_D,
        }

    @torch.no_grad()
    def load_state_dict(self, s: dict) -> None:
        for fp, d in zip(self.live, s["live"]):
            fp.data.copy_(d)
        for sh, d in zip(self.shadow, s["shadow"]):
            sh.copy_(d)
        for fp, d in zip(self.inv, s["inv"]):
            fp.data.copy_(d)
        if s["out"] is not None:
            for fp, d in zip(self.out, s["out"]):
                fp.data.copy_(d)
            for o, d in zip(self.opt_out, s["opt_out"]):
                o.load_state_dict(d)
        for o, d in zip(self.opt_cells, s["opt_cells"]):
            o.load_state_dict(d)
        for o, d in zip(self.opt_inv, s["opt_inv"]):
            o.load_state_dict(d)
        self.term_ema = s["term_ema"].clone()
        self.term_started = [list(r) for r in s["term_started"]]
        self.cp_fast, self.cp_slow = s["cp_fast"].clone(), s["cp_slow"].clone()
        self.cp_started = bool(s["cp_started"])
        self.m, self.ach = s["m"].clone(), s["ach"].clone()
        self.fifo.buf.copy_(s["fifo_buf"])
        self.fifo.count = int(s["fifo_count"])
        self.targets.load_state_dict(s["targets"])
        self.last_D = s["last_D"].clone()
