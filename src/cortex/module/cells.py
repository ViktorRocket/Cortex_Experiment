"""Cell machinery shared by the roles (spec 4.4, G4).

Each role keeps its parameters in one flat tensor (units x params); named
slices of a row are viewed as matrices, stored input-major, and every cell of
the role runs in one batched matrix multiply.
"""
from __future__ import annotations

import math
import warnings

import torch

# The leaves' .grad are strided views of one flat buffer (by design); PyTorch warns
# that this layout may be slower, which the per-phase timing showed it isn't.
warnings.filterwarnings("ignore", message="grad and param do not obey the gradient layout contract")


class FlatParams:
    """A (units x N) parameter tensor with named slices.

    layout: list of (name, shape, fan_in); fan_in sets the init bound
    1/sqrt(fan_in) (PyTorch's default for Linear weights and biases, and for
    GRU weights with fan_in = hidden).

    Autograd sees one leaf per slice. Each leaf shares storage with the flat
    `data` tensor, and its .grad is a view of the flat `grad` tensor, so
    backward accumulates straight into one buffer that the optimiser, the
    gradient clip and the shadow update work on. Never set a leaf's .grad to
    None: zero the buffer with zero_grad().
    """

    def __init__(self, units: int, layout: list, device):
        self.layout = layout
        self.slices = {}
        off = 0
        for name, shape, fan_in in layout:
            n = math.prod(shape)
            self.slices[name] = (off, off + n, tuple(shape), fan_in)
            off += n
        self.N = off
        self.U = units
        self.data = torch.zeros(units, off, device=device)
        self.grad = torch.zeros(units, off, device=device)
        self.leaves = {}
        for name, (s, e, shape, _) in self.slices.items():
            leaf = self.data[:, s:e].view(units, *shape).detach().requires_grad_(True)
            leaf.grad = self.grad[:, s:e].view(units, *shape)
            self.leaves[name] = leaf

    def view(self, name: str, src: torch.Tensor | None = None) -> torch.Tensor:
        if src is None:
            return self.leaves[name]
        s, e, shape, _ = self.slices[name]
        return src[:, s:e].view(src.shape[0], *shape)

    def zero_grad(self) -> None:
        self.grad.zero_()

    def init_uniform(self, gen: torch.Generator, units: int | None = None) -> torch.Tensor:
        """Draw a (units x N) CPU block with each slice uniform in +-1/sqrt(fan_in)."""
        u = self.U if units is None else units
        out = torch.empty(u, self.N)
        for name, (s, e, shape, fan_in) in self.slices.items():
            b = 1.0 / math.sqrt(fan_in)
            out[:, s:e].uniform_(-b, b, generator=gen)
        return out


def gru_layout(n_in: int, hidden: int, n_out: int) -> list:
    return [("W_ih", (n_in, 3 * hidden), hidden), ("b_ih", (1, 3 * hidden), hidden),
            ("W_hh", (hidden, 3 * hidden), hidden), ("b_hh", (1, 3 * hidden), hidden),
            ("W_out", (hidden, n_out), hidden), ("b_out", (1, n_out), hidden)]


def mlp_layout(n_in: int, hidden: int, n_out: int) -> list:
    return [("W1", (n_in, hidden), n_in), ("b1", (1, hidden), n_in),
            ("W2", (hidden, n_out), hidden), ("b2", (1, n_out), hidden)]


def mlp_forward(fp: FlatParams, x: torch.Tensor, src: torch.Tensor | None = None) -> torch.Tensor:
    """x (U, B, n_in) -> (U, B, n_out): ReLU hidden layer, linear output."""
    h = torch.relu(torch.baddbmm(fp.view("b1", src), x, fp.view("W1", src)))
    return torch.baddbmm(fp.view("b2", src), h, fp.view("W2", src))


def gru_forward(fp: FlatParams, u: torch.Tensor, h: torch.Tensor):
    """A standard GRU step (PyTorch GRUCell, gate order reset, update, new) and the linear head.

    u (U, B, n_in) gated input, h (U, B, H). Returns (h', head output (U, B, n_out)).
    """
    gi = torch.baddbmm(fp.view("b_ih"), u, fp.view("W_ih"))
    gh = torch.baddbmm(fp.view("b_hh"), h, fp.view("W_hh"))
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    h_new = (1.0 - z) * n + z * h
    out = torch.baddbmm(fp.view("b_out"), h_new, fp.view("W_out"))
    return h_new, out


def gate_params(units: int, n_in: int, init: float, device) -> FlatParams:
    """One gate vector per unit (F group, V cell, A cell), gamma starting at `init`."""
    fp = FlatParams(units, [("gamma", (n_in,), 1)], device)
    with torch.no_grad():
        fp.data.fill_(init)
    return fp


def gate_values(gamma: torch.Tensor, floor: float) -> torch.Tensor:
    """g = floor + (1 - floor) * sigmoid(gamma); a gate never closes fully (N21)."""
    return floor + (1.0 - floor) * torch.sigmoid(gamma)


def axon_matrices(units: int, hidden: int, axon: int, gen: torch.Generator) -> torch.Tensor:
    """Fixed R_ax with orthonormal rows, stored input-major as (units, hidden, axon)."""
    g = torch.randn(units, hidden, axon, generator=gen)
    q, _ = torch.linalg.qr(g)                    # orthonormal columns
    return q


def clip_rows_(grad: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Per-unit gradient clipping: scale each row to L2 norm <= max_norm."""
    norms = grad.norm(dim=1, keepdim=True)
    grad.mul_(torch.clamp(max_norm / (norms + 1e-6), max=1.0))
    return norms.squeeze(1)
