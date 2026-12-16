"""The cortex module: 342 cells in fixed roles talking through the com string (spec 4, 4.13).

The module receives only the frame and the button it actually pressed. Its
learning step takes exactly three things: the step number, the next frame and
the executed button. Everything that trains it is made inside it.

All I modules of a run live in one object; every tensor has a leading module
dimension and nothing crosses between modules.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import Config
from ..seeding import torch_generator
from .comstring import ComString, module_layout
from .core import Core, erv
from .fgroups import FGroups
from .homeostasis import Homeostasis
from .psheets import PSheets
from .va import Rollout, VARole, gae, ppo_update
from .wiring import build_wiring

CPU_GENS = ("init", "wiring", "bootstrap")
DEV_GENS = ("acting", "replay", "ppo")
OUTLOOK_GENS = ("p_value_init", "p_value_replay")      # created last (4.6, N32)


class Cortex:
    def __init__(self, cfg: Config, device=None):
        self.cfg = cfg
        dev = torch.device(device or cfg.device)
        self.device = dev
        self.I = I = cfg.modules
        seed = cfg.genome_seed
        self.gens = {n: torch_generator(f"{seed}:{n}", "cpu") for n in CPU_GENS}
        self.gens.update({n: torch_generator(f"{seed}:{n}", dev) for n in DEV_GENS})

        self.layout = lay = module_layout(cfg)
        self.S = ComString(I, lay, dev)
        self.wiring = build_wiring(cfg, lay, I, self.gens["wiring"])
        g = self.gens["init"]
        self.P = PSheets(cfg, I, dev, g)
        self.F = FGroups(cfg, I, self.wiring["f_idx"], dev, g)
        self.V = VARole(cfg, I, cfg.v_cells, 1, self.wiring["v_idx"], self.wiring["v_reg"], lay.L, dev, g)
        self.A = VARole(cfg, I, cfg.a_cells, cfg.n_buttons, self.wiring["a_idx"], self.wiring["a_reg"], lay.L, dev, g)
        self.hF = Homeostasis(cfg, I * cfg.f_cells, dev)
        self.hV = Homeostasis(cfg, I * cfg.v_cells, dev)
        self.hA = Homeostasis(cfg, I * cfg.a_cells, dev)
        com = (lay.sizes["fcom"], lay.sizes["vcom"], lay.sizes["acom"])
        self.core = Core(cfg, I, sum(com), com)
        self.roll = Rollout(cfg, self.V, self.A, dev)
        # the outlook term's own generators, created after everything else
        self.gens.update({n: torch_generator(f"{seed}:{n}", "cpu") for n in OUTLOOK_GENS})
        if cfg.outlook:
            self.P.init_outlook(self.gens["p_value_init"])

        self.learning = True
        self.x_t = None
        self.D_t = None
        self.vbar_t = np.zeros(I)
        self._yV = self._yA = None
        self.last_ppo = None
        self.last_metrics = None

    # ----------------------------------------------------------------- reset
    @torch.no_grad()
    def reset(self, frame) -> None:
        """Frame only: write x_1 to the retina, make it the current frame, push it (4.13).
        Resets nothing else: no hidden state, no statistics, no rollout."""
        x = torch.as_tensor(np.asarray(frame), dtype=torch.float32, device=self.device)
        self.S.write[:, self.layout.sl("retina")] = x.reshape(self.I, -1)
        self.x_t = x
        self.P.fifo.push(x)

    def _inhibition(self):
        c = self.core
        return (torch.as_tensor(c.inhibition, dtype=torch.float32, device=self.device),
                torch.as_tensor(c.region_means, dtype=torch.float32, device=self.device))

    # ------------------------------------------------------------------- act
    @torch.no_grad()
    def act(self, t: int) -> np.ndarray:
        cfg, S, lay, I = self.cfg, self.S, self.layout, self.I
        # 1 swap: publishes x_t, efference a_{t-1}, chemicals, F com, measurement lines
        S.swap()
        # 2 P pass with the shadow weights -> D_t; write the drivers; swap
        D = self.P.act_pass(S.read[:, lay.sl("retina")])
        S.write[:, lay.sl("drivers")] = D
        S.swap()
        self.D_t = D
        # 3 PPO at a full rollout: bootstrap from a V-only tick that advances nothing
        self.last_ppo = None
        if self.roll.full:
            if self.learning:
                inh, rm = self._inhibition()
                _, vals, _ = self.V.tick(self.V.gather(S.read, inh, rm), self.hV.a, self.hV.c)
                boot = vals.view(I, cfg.v_cells).mean(dim=1).double().cpu().numpy()
                adv, ret = gae(cfg, self.roll, boot)
                if cfg.outlook:
                    self.P.targets.add(torch.as_tensor(ret.T, device=self.device), self.roll.fid.copy())
                with torch.enable_grad():
                    self.last_ppo = ppo_update(cfg, self.V, self.A, self.roll, adv, ret, self.gens["ppo"])
            self.roll.clear()
        # 4 V/A tick
        inh, rm = self._inhibition()
        xV = self.V.gather(S.read, inh, rm)
        xA = self.A.gather(S.read, inh, rm)
        hV0, hA0 = self.V.h, self.A.h
        hV1, vals, yV = self.V.tick(xV, self.hV.a, self.hV.c)
        hA1, logits, yA = self.A.tick(xA, self.hA.a, self.hA.c)
        S.write[:, lay.sl("vcom")] = yV.reshape(I, -1)
        S.write[:, lay.sl("acom")] = yA.reshape(I, -1)
        S.write[:, lay.sl("values")] = vals.reshape(I, -1)
        S.write[:, lay.sl("outputs")] = logits.reshape(I, -1)
        S.swap()
        # 5 decoder: mean vote, tempered softmax, always sampled
        z = S.read[:, lay.sl("outputs")].view(I, cfg.a_cells, cfg.n_buttons).mean(dim=1)
        temp = torch.as_tensor(self.core.temp, dtype=torch.float32, device=self.device)
        logp = torch.log_softmax(z / temp.unsqueeze(1), dim=1)
        a = torch.multinomial(logp.exp(), 1, generator=self.gens["acting"]).squeeze(1)
        vbar = S.read[:, lay.sl("values")].mean(dim=1)
        out = torch.stack([a.to(torch.float64), logp.gather(1, a.unsqueeze(1)).squeeze(1).double(),
                           vbar.double()], dim=1).cpu().numpy()
        a_np = out[:, 0].astype(np.int64)
        # 6 keep for learning, then advance the hidden states
        self.roll.keep(xV, xA, hV0.squeeze(1), hA0.squeeze(1), a_np, out[:, 1], out[:, 2],
                       self.core.temp.copy(), self.P.fifo.count - 1)
        self.vbar_t = out[:, 2]
        self.V.h, self.A.h = hV1, hA1
        self._yV, self._yA = yV, yA
        return a_np

    # ----------------------------------------------------------------- learn
    @torch.no_grad()
    def learn(self, t: int, frame, action) -> dict:
        cfg, S, lay, I = self.cfg, self.S, self.layout, self.I
        x_next = torch.as_tensor(np.asarray(frame), dtype=torch.float32, device=self.device)
        a = torch.as_tensor(np.asarray(action), dtype=torch.long, device=self.device)
        # 7 efference (the executed button) and the next frame
        S.write[:, lay.sl("efference")] = torch.nn.functional.one_hot(a, cfg.n_buttons).float()
        S.write[:, lay.sl("retina")] = x_next.reshape(I, -1)
        # 8 P
        with torch.enable_grad():
            D_next, pm = self.P.learn(t, self.x_t, x_next, a, self.D_t, self.gens["replay"],
                                      self.gens["p_value_replay"], self.learning)
        # 9 F
        with torch.enable_grad():
            fo = self.F.learn(t, self.D_t, D_next, a, self.gens["bootstrap"], self.hF.a, self.hF.c,
                              self.learning)
        S.write[:, lay.sl("measure")] = torch.cat([fo["mu"], fo["logvar"]], dim=2).reshape(I, -1)
        S.write[:, lay.sl("fcom")] = fo["axon"].reshape(I, -1)
        # 10 core
        raw = erv(fo["mu"], fo["logvar"], cfg.f_groups)
        com = S.write[:, lay.starts["fcom"]:lay.starts["acom"] + lay.sizes["acom"]]
        ach = self.P.ach_chemical()
        small = torch.stack([raw, fo["err"].double(), ach.double(), fo["loss"].double()], dim=1).cpu().numpy()
        com_np = com.double().cpu().numpy()
        chem, log = self.core.step(t, small[:, 0], small[:, 1], self.vbar_t, small[:, 2], com_np)
        S.write[:, lay.sl("chemicals")] = torch.as_tensor(chem, device=self.device)
        # 11 rollout: R_t is the reinforcement for a_t
        self.roll.reward(log["R"])
        # 12 homeostasis on F's outputs from this step and V's and A's from act(t)
        self.hF.update(fo["axon"])
        self.hV.update(self._yV)
        self.hA.update(self._yA)
        # 13
        self.x_t = x_next

        log["f_loss"] = small[:, 3]
        log["vbar"] = self.vbar_t
        if pm is not None:
            keys = ("ce", "var", "cov", "out_mse", "m", "ach", "outlook")
            pk = torch.stack([pm[k].float() for k in keys], dim=1).cpu().numpy()     # (I, 7, 3)
            for i, k in enumerate(keys):
                log[k] = pk[:, i]
        self.last_metrics = log
        return log

    # ------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        return {
            "config": self.cfg.to_dict(),
            "S_read": self.S.read, "S_write": self.S.write,
            "P": self.P.state_dict(), "F": self.F.state_dict(), "V": self.V.state_dict(), "A": self.A.state_dict(),
            "hF": self.hF.state_dict(), "hV": self.hV.state_dict(), "hA": self.hA.state_dict(),
            "core": self.core.state_dict(), "roll": self.roll.state_dict(),
            "gens": {n: g.get_state() for n, g in self.gens.items()},
            "x_t": self.x_t, "D_t": self.D_t, "vbar_t": self.vbar_t,
            "wiring": self.wiring,
        }

    @torch.no_grad()
    def load_state_dict(self, s: dict) -> None:
        for k in ("f_idx", "v_idx", "a_idx"):
            if not torch.equal(self.wiring[k], s["wiring"][k].to(self.wiring[k].device)):
                raise ValueError(f"checkpoint genome differs ({k})")
        self.S.read.copy_(s["S_read"])
        self.S.write.copy_(s["S_write"])
        self.P.load_state_dict(s["P"])
        self.F.load_state_dict(s["F"])
        self.V.load_state_dict(s["V"])
        self.A.load_state_dict(s["A"])
        self.hF.load_state_dict(s["hF"])
        self.hV.load_state_dict(s["hV"])
        self.hA.load_state_dict(s["hA"])
        self.core.load_state_dict(s["core"])
        self.roll.load_state_dict(s["roll"])
        for n, st in s["gens"].items():
            self.gens[n].set_state(st.cpu() if st.device.type != "cpu" else st)
        self.x_t = s["x_t"].clone()
        self.D_t = None if s["D_t"] is None else s["D_t"].clone()
        self.vbar_t = np.array(s["vbar_t"])
