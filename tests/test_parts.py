"""String, wiring, Adam and core pieces (spec 4.2, 4.3, 4.8, 4.12)."""
import math

import numpy as np
import torch

from cortex.config import Config
from cortex.module.adam import BatchedAdam
from cortex.module.cells import FlatParams
from cortex.module.comstring import ComString, module_layout
from cortex.module.core import Core, erv
from cortex.module.wiring import build_wiring
from cortex.seeding import torch_generator


def test_layout():
    lay = module_layout(Config())
    assert lay.L == 22_891
    assert [lay.sizes[n] for n in lay.names] == [7056, 3, 8, 3424, 1280, 256, 512, 96, 16, 10240]


def test_swap_keeps_unwritten_slots():
    """N1: copy-on-swap; a slot nobody writes keeps its value."""
    lay = module_layout(Config())
    S = ComString(2, lay, "cpu")
    S.write[:, 5] = 3.0
    S.swap()
    assert (S.read[:, 5] == 3.0).all() and (S.write[:, 5] == 3.0).all()
    S.write[:, 6] = 4.0           # write another slot; slot 5 untouched
    S.swap()
    assert (S.read[:, 5] == 3.0).all() and (S.read[:, 6] == 4.0).all()


def test_wiring_rules():
    cfg = Config()
    lay = module_layout(cfg)
    w = build_wiring(cfg, lay, 4, torch_generator("300:wiring", "cpu"))
    assert w["f_idx"].shape == (4, 16, 64) and w["v_idx"].shape == (4, 16, 136) and w["a_idx"].shape == (4, 32, 136)
    chem = torch.arange(lay.starts["chemicals"], lay.starts["chemicals"] + 8)
    assert (w["v_idx"][..., 128:] == chem).all() and (w["a_idx"][..., 128:] == chem).all()

    def frac(idx, name):
        s = lay.sl(name)
        return ((idx >= s.start) & (idx < s.stop)).float().sum(-1).mean().item()

    a = w["a_idx"][..., :128]
    assert 75 < frac(a, "drivers") < 85            # about 80 driver slots
    com = frac(a, "fcom") + frac(a, "vcom") + frac(a, "acom")
    assert 43 < com < 53                             # about 48 com slots
    assert frac(a, "efference") < 0.3                # most actors never read the button
    assert frac(w["v_idx"][..., :128], "vcom") == 0
    # bleed puts some edges on regions outside the pools (retina, chemicals, outputs ...)
    outside = sum(frac(a, n) for n in ("retina", "chemicals", "outputs", "values"))
    assert 1.0 < outside < 3.5


def test_genome_is_batched_over_modules():
    """N45: a module's genome depends on how many modules are built."""
    cfg = Config()
    lay = module_layout(cfg)
    w4 = build_wiring(cfg, lay, 4, torch_generator("300:wiring", "cpu"))
    w2 = build_wiring(cfg, lay, 2, torch_generator("300:wiring", "cpu"))
    assert not torch.equal(w4["v_idx"][1], w2["v_idx"][1])


def test_batched_adam_equals_torch_adam():
    """N33/G5: per-unit counters, masks and per-module rates give standard Adam per unit."""
    torch.manual_seed(0)
    U, N = 6, 7
    fp = FlatParams(U, [("w", (N,), 1)], "cpu")
    with torch.no_grad():
        fp.data.copy_(torch.randn(U, N))
    refs = [torch.nn.Parameter(fp.data[i].clone()) for i in range(U)]
    opts = [torch.optim.Adam([r], lr=1e-2) for r in refs]
    adam = BatchedAdam(fp)
    gen = torch.Generator().manual_seed(1)
    for step in range(25):
        g = torch.randn(U, N, generator=gen)
        mask = torch.rand(U, generator=gen) < 0.6
        fp.grad.copy_(g)
        adam.step(1e-2, mask=mask)
        for i in range(U):
            if mask[i]:
                refs[i].grad = g[i].clone()
                opts[i].step()
    for i in range(U):
        assert torch.allclose(fp.data[i], refs[i].detach(), atol=1e-6), i
    # blocks with a per-block learning rate
    fp2 = FlatParams(4, [("w", (3,), 1)], "cpu")
    with torch.no_grad():
        fp2.data.copy_(torch.randn(4, 3))
    blocks = BatchedAdam(fp2, blocks=2)
    ref = [torch.nn.Parameter(fp2.data[2 * b:2 * b + 2].clone()) for b in range(2)]
    lrs = torch.tensor([1e-2, 3e-3], dtype=torch.float64)
    ropt = [torch.optim.Adam([ref[b]], lr=float(lrs[b])) for b in range(2)]
    for step in range(10):
        g = torch.randn(4, 3, generator=gen)
        fp2.grad.copy_(g)
        blocks.step(lrs)
        for b in range(2):
            ref[b].grad = g[2 * b:2 * b + 2].clone()
            ropt[b].step()
    assert torch.allclose(fp2.data, torch.cat([r.detach() for r in ref]), atol=1e-6)


def test_erv():
    mu = torch.zeros(1, 10, 4)
    mu[0, :5, 0] = torch.tensor([0., 1., 2., 3., 4.])      # group 0, entry 0: unbiased var 2.5
    logvar = torch.zeros(1, 10, 4)                         # sigma = 1
    raw = erv(mu, logvar, groups=2)
    assert math.isclose(raw.item(), (2.5 / (1 + 1e-8)) / 4 / 2, rel_tol=1e-9)


def test_core_drive_and_warmups():
    cfg = Config()
    core = Core(cfg, 2, 8, (4, 2, 2))
    com = np.zeros((2, 8))
    chem, log = core.step(1, np.array([1e-3, 2e-3]), np.array([0.5, 0.7]), np.zeros(2), np.zeros(2), com)
    assert (log["DA"] == 0).all() and (log["P"] == 0).all()           # first step: DA 0, slow-P z 0
    assert (log["bore"] == 0).all() and (log["temp"] == 1).all()
    assert np.allclose(core.slow.m, [0.5, 0.7]) and (core.slow.v == 0).all()
    chem, log = core.step(2, np.array([1e-3, 2e-3]), np.array([0.9, 0.7]), np.array([0.1, 0.2]), np.zeros(2), com)
    # slow P at n = 1: alpha = 0.5 -> exact mean of two, variance 0.5 delta^2
    assert np.isclose(core.slow.m[0], 0.7) and np.isclose(core.slow.v[0], 0.5 * 0.4 ** 2)
    lam = np.clip(0.5 + 0.3 * (core.strain - 0.0), 0, 1)
    assert np.allclose(log["lam"], lam)
    assert np.allclose(log["R"], (1 - lam) * log["C"] + lam * log["P"])
    assert chem.dtype == np.float32 and chem.shape == (2, 8)
