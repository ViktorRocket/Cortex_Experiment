"""The com string: one flat float32 vector per module, double-buffered (spec 4.2, N1)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import Config

SIDE = 84
CHEMICALS = ("R", "NORM", "NE", "TEMP", "DA", "ACh", "chi2", "STRAIN")
P_GRID = (13, 6, 3)                 # P1, P2, P3 sheets are 13x13, 6x6, 3x3 cells


@dataclass(frozen=True)
class Layout:
    names: tuple
    starts: dict
    sizes: dict
    L: int

    def sl(self, name: str) -> slice:
        return slice(self.starts[name], self.starts[name] + self.sizes[name])

    def idx(self, name: str) -> torch.Tensor:
        return torch.arange(self.starts[name], self.starts[name] + self.sizes[name])

    def region_of(self, index: torch.Tensor) -> list:
        out = []
        for i in index.flatten().tolist():
            for n in self.names:
                if self.starts[n] <= i < self.starts[n] + self.sizes[n]:
                    out.append(n)
                    break
        return out


def module_layout(cfg: Config) -> Layout:
    p_cells = sum(g * g for g in P_GRID)
    regions = (
        ("retina", SIDE * SIDE),
        ("efference", cfg.n_buttons),
        ("chemicals", cfg.n_chemicals),
        ("drivers", p_cells * cfg.axon),
        ("fcom", cfg.f_cells * cfg.axon),
        ("vcom", cfg.v_cells * cfg.axon),
        ("acom", cfg.a_cells * cfg.axon),
        ("outputs", cfg.a_cells * cfg.n_buttons),
        ("values", cfg.v_cells),
        ("measure", cfg.f_cells * cfg.f_drivers * 2),
    )
    starts, sizes, off = {}, {}, 0
    for n, s in regions:
        starts[n], sizes[n] = off, s
        off += s
    return Layout(tuple(n for n, _ in regions), starts, sizes, off)


class ComString:
    """Writes go to the write buffer, reads gather from the read buffer.

    A swap exchanges the two buffers and then copies the new read buffer into
    the new write buffer, so a slot nobody writes keeps its value.
    """

    def __init__(self, n_modules: int, layout: Layout, device):
        self.layout = layout
        self.read = torch.zeros(n_modules, layout.L, device=device)
        self.write = torch.zeros(n_modules, layout.L, device=device)

    def swap(self) -> None:
        self.read, self.write = self.write, self.read
        self.write.copy_(self.read)
