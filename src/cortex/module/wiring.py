"""The genome: who reads which string slots (spec 4.3). Drawn once, never changed."""
from __future__ import annotations

import torch

from ..config import Config
from .comstring import Layout

# region codes for the inhibition subtraction (4.8)
REG_NONE, REG_F, REG_V, REG_A = 0, 1, 2, 3


def _without_replacement(gen: torch.Generator, prefix: tuple, pool: int, k: int) -> torch.Tensor:
    keys = torch.rand(*prefix, pool, generator=gen)
    return keys.argsort(dim=-1)[..., :k]


def _bleed(gen, sampled: torch.Tensor, allowed: torch.Tensor, p: float) -> torch.Tensor:
    mask = torch.rand(sampled.shape, generator=gen) < p
    repl = allowed[torch.randint(len(allowed), sampled.shape, generator=gen)]
    return torch.where(mask, repl, sampled)


def build_wiring(cfg: Config, layout: Layout, n_modules: int, gen: torch.Generator) -> dict:
    """All modules' genomes as one batch (N45). Indices are absolute string slots,
    except f_idx, which is relative to the driver region."""
    I = n_modules
    lay = layout
    n_drivers = lay.sizes["drivers"]
    eff = lay.idx("efference")
    drv = lay.idx("drivers")
    fcom, vcom, acom = lay.idx("fcom"), lay.idx("vcom"), lay.idx("acom")
    chem = lay.idx("chemicals")
    everything = torch.arange(lay.L)

    def all_but(*names):
        keep = torch.ones(lay.L, dtype=torch.bool)
        for n in names:
            keep[lay.sl(n)] = False
        return everything[keep]

    # draw order: F tables, V samples, V bleed, A samples, A bleed
    f_idx = _without_replacement(gen, (I, cfg.f_groups), n_drivers, cfg.f_drivers)

    v_pool = torch.cat([eff, drv, fcom, acom])                       # 5,219 slots
    v_s = v_pool[_without_replacement(gen, (I, cfg.v_cells), len(v_pool), cfg.fan_in)]
    v_s = _bleed(gen, v_s, all_but("vcom", "values", "measure"), cfg.bleed)

    a_pool = torch.cat([eff, drv, fcom, vcom, acom])                 # 5,475 slots
    a_s = a_pool[_without_replacement(gen, (I, cfg.a_cells), len(a_pool), cfg.fan_in)]
    a_s = _bleed(gen, a_s, all_but("measure"), cfg.bleed)

    v_idx = torch.cat([v_s, chem.expand(I, cfg.v_cells, -1)], dim=-1)   # 136 inputs
    a_idx = torch.cat([a_s, chem.expand(I, cfg.a_cells, -1)], dim=-1)

    w = {"f_idx": f_idx, "v_idx": v_idx, "a_idx": a_idx,
         "v_reg": region_codes(lay, v_idx), "a_reg": region_codes(lay, a_idx)}
    check_forbidden(lay, w)
    return w


def region_codes(lay: Layout, idx: torch.Tensor) -> torch.Tensor:
    code = torch.zeros_like(idx)
    for name, c in (("fcom", REG_F), ("vcom", REG_V), ("acom", REG_A)):
        s = lay.sl(name)
        code[(idx >= s.start) & (idx < s.stop)] = c
    return code


def _in(lay: Layout, idx: torch.Tensor, name: str) -> torch.Tensor:
    s = lay.sl(name)
    return (idx >= s.start) & (idx < s.stop)


def check_forbidden(lay: Layout, w: dict) -> None:
    """Forbidden wires (4.3), asserted at build time."""
    f_abs = w["f_idx"] + lay.starts["drivers"]
    assert bool(_in(lay, f_abs, "drivers").all()), "F reads only drivers (+ the efference)"
    for g in w["f_idx"].reshape(-1, w["f_idx"].shape[-1]):
        assert len(set(g.tolist())) == len(g), "F driver slots are distinct"
    v, a = w["v_idx"], w["a_idx"]
    assert not bool(_in(lay, v, "vcom").any()), "V never reads V com"
    assert not bool(_in(lay, v, "values").any()), "V never reads the value lines"
    assert not bool(_in(lay, v, "measure").any()), "no cell reads the measurement lines"
    assert not bool(_in(lay, a, "measure").any()), "no cell reads the measurement lines"
    # P reads only the retina (by construction: P1's patches are a window view of the frame).
