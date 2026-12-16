"""Whole modules on the CPU (spec 4, 4.13, 10a)."""
import copy

import numpy as np
import pytest
import torch

from cortex.config import Config
from cortex.env.pong import Pong
from cortex.module.agent import Cortex
from cortex.seeding import env_seed

I = 2


def make(**kw):
    cfg = Config(modules=I, device="cpu", **kw)
    return Cortex(cfg)


def play(m, env, t0, n, record=None):
    for t in range(t0, t0 + n):
        a = m.act(t)
        x, info = env.step(a)
        log = m.learn(t, x, a)
        if record is not None:
            record.append((a.copy(), log["R"].copy()))
    return t0 + n


@pytest.fixture(scope="module")
def warm():
    """A module past its first PPO update and into VICReg and the outlook term."""
    torch.random.manual_seed(12345)
    np.random.seed(12345)
    g_torch = torch.random.get_rng_state()
    g_np = np.random.get_state()[1].copy()
    m = make()
    env = Pong(I, env_seed(300), screen="bars")
    m.reset(env.reset())
    t = play(m, env, 1, 140)
    rng_ok = (torch.equal(torch.random.get_rng_state(), g_torch)
              and np.array_equal(np.random.get_state()[1], g_np))
    return {"m": m, "env": env, "t": t, "rng_ok": rng_ok}


def test_no_global_generator_is_used(warm):
    """Every part draws from its own named generator (4.14): building and running
    a module leaves the global generators untouched."""
    assert warm["rng_ok"]


def test_shapes_and_counts(warm):
    m = warm["m"]
    assert sum(m.P.cells) == 214 and m.F.C == 80 and m.V.n == 16 and m.A.n == 32
    n = lambda fp: fp.N
    assert n(m.P.live[0]) * 169 + n(m.P.live[1]) * 36 + n(m.P.live[2]) * 9 == 3_376_824
    assert n(m.F.params) * 80 + 16 * 67 == 5_091_312
    assert n(m.V.params) * 16 + 16 * 136 == 1_146_192
    assert n(m.A.params) * 32 + 32 * 136 == 2_298_848


def test_first_ppo_ratio_is_one():
    """PPO recomputes with the acting weights first: ratio 1 at the first minibatch (N19)."""
    m = make(outlook=False)
    env = Pong(I, env_seed(300), screen="bars")
    m.reset(env.reset())
    play(m, env, 1, 128)
    m.act(129)
    assert m.last_ppo is not None and m.last_ppo["ratio0"] < 1e-5


def test_step_cycle_timing():
    """N1: at act(t), V and A see the drivers of x_t (no lag), and F com, the chemicals and
    the efference from learn(t-1)."""
    m = make()
    env = Pong(I, env_seed(300), screen="pixels")
    m.reset(env.reset())
    play(m, env, 1, 5)
    lay = m.layout
    fcom_written = m.S.write[:, lay.sl("fcom")].clone()          # by learn(5)
    chem_written = m.S.write[:, lay.sl("chemicals")].clone()
    eff_written = m.S.write[:, lay.sl("efference")].clone()
    seen = {}
    orig = m.V.gather

    def spy(read, *a):
        seen["read"] = read.clone()
        return orig(read, *a)

    m.V.gather = spy
    m.act(6)
    r = seen["read"]
    assert torch.equal(r[:, lay.sl("drivers")], m.D_t)            # this frame's drivers
    assert torch.equal(r[:, lay.sl("fcom")], fcom_written)         # one step late
    assert torch.equal(r[:, lay.sl("chemicals")], chem_written)
    assert torch.equal(r[:, lay.sl("efference")], eff_written)     # a_5
    # the decoder read the logits just written
    out = m.S.read[:, lay.sl("outputs")]
    assert torch.equal(m.S.write[:, lay.sl("outputs")], out)


def test_f_forward_ignores_next_frame():
    """N5: F's outputs at learn(t) don't depend on x_{t+1}; its error does."""
    m = make()
    env = Pong(I, env_seed(300), screen="pixels")
    m.reset(env.reset())
    play(m, env, 1, 3)
    a = m.act(4)
    x, _ = env.step(a)
    m2 = copy.deepcopy(m)
    m.learn(4, x, a)
    m2.learn(4, np.clip(x + 0.5 * np.random.default_rng(0).random(x.shape).astype(np.float32), 0, 1), a)
    mu1 = m.S.write[:, m.layout.sl("measure")]
    mu2 = m2.S.write[:, m.layout.sl("measure")]
    assert torch.equal(mu1, mu2)
    assert not np.allclose(m.last_metrics["err"], m2.last_metrics["err"])


def test_no_gradient_into_p_from_f_v_a(warm):
    """N15: F's targets are detached, drivers carry no gradient, PPO treats its inputs as data."""
    m = copy.deepcopy(warm["m"])
    for fp in m.P.live + m.P.inv + m.P.out:
        fp.zero_grad()
    D = m.P.act_pass(m.S.read[:, m.layout.sl("retina")])
    assert not D.requires_grad
    with torch.enable_grad():
        m.F.learn(200, D, D + 0.1, torch.zeros(I, dtype=torch.long), torch.Generator().manual_seed(0),
                  m.hF.a, m.hF.c)
    for fp in m.P.live + m.P.inv + m.P.out:
        assert fp.grad.abs().sum() == 0


def test_gradient_paths():
    """N18: an F cell's loss reaches only that cell and its group's gates; a V cell's value
    loss reaches only that cell; the policy loss reaches every actor and never V."""
    m = make()
    x = torch.randn(I * 80, 1, 67)
    # F: loss on cell 7 (group 1, member 2) of module 0
    with torch.enable_grad():
        g = torch.sigmoid(m.F.gates.view("gamma")).repeat_interleave(5, dim=0)
        from cortex.module.cells import gru_forward
        _, out = gru_forward(m.F.params, g.unsqueeze(1) * x, m.F.h)
        m.F.params.zero_grad(), m.F.gates.zero_grad()
        out[7].sum().backward()
    rows = m.F.params.grad.abs().sum(1).nonzero().flatten().tolist()
    grows = m.F.gates.grad.abs().sum(1).nonzero().flatten().tolist()
    assert rows == [7] and grows == [1]
    # V: value loss on V cell 3 of module 1
    with torch.enable_grad():
        xv = torch.randn(m.V.U, 4, 136)
        hv = torch.zeros(m.V.U, 4, 100)
        v = m.V.recompute(xv, hv)
        m.V.params.zero_grad()
        v[16 + 3].sum().backward()
    assert m.V.params.grad.abs().sum(1).nonzero().flatten().tolist() == [19]
    # A: the mean vote reaches every actor of that module, and nothing of V
    with torch.enable_grad():
        xa = torch.randn(m.A.U, 4, 136)
        logits = m.A.recompute(xa, torch.zeros(m.A.U, 4, 100))
        z = logits.view(I, 32, 4, 3).mean(dim=1)
        m.A.params.zero_grad(), m.V.params.zero_grad()
        torch.log_softmax(z[0], -1)[:, 1].sum().backward()
    assert m.A.params.grad.abs().sum(1).nonzero().flatten().tolist() == list(range(32))
    assert m.V.params.grad.abs().sum() == 0


def test_outlook_term_leaves_every_other_weight_and_draw_unchanged():
    """N32: the outlook term's generators are separate and created last."""
    on, off = make(outlook=True), make(outlook=False)
    for a, b in [(on.P.live[0].data, off.P.live[0].data), (on.P.inv[2].data, off.P.inv[2].data),
                 (on.F.params.data, off.F.params.data), (on.V.params.data, off.V.params.data),
                 (on.A.params.data, off.A.params.data), (on.F.R_ax, off.F.R_ax)]:
        assert torch.equal(a, b)
    for k in ("f_idx", "v_idx", "a_idx"):
        assert torch.equal(on.wiring[k], off.wiring[k])
    # the term starts at learn(129): the first 128 steps are identical
    rec_on, rec_off = [], []
    for m, rec in ((on, rec_on), (off, rec_off)):
        env = Pong(I, env_seed(300), screen="bars")
        m.reset(env.reset())
        play(m, env, 1, 128, rec)
    for (a1, r1), (a2, r2) in zip(rec_on, rec_off):
        assert np.array_equal(a1, a2) and np.array_equal(r1, r2)


def test_checkpoint_round_trip(tmp_path):
    """A restored module continues exactly as the original (on the CPU)."""
    m = make()
    env = Pong(I, env_seed(300), screen="bars")
    m.reset(env.reset())
    t = play(m, env, 1, 135)
    torch.save(m.state_dict(), tmp_path / "ck.pt")
    env_copy = copy.deepcopy(env)
    rec1 = []
    play(m, env, t, 10, rec1)
    m2 = make()
    m2.load_state_dict(torch.load(tmp_path / "ck.pt", weights_only=False))
    rec2 = []
    play(m2, env_copy, t, 10, rec2)
    for (a1, r1), (a2, r2) in zip(rec1, rec2):
        assert np.array_equal(a1, a2) and np.allclose(r1, r2, rtol=0, atol=0)


def test_frozen_mode_changes_no_weight(warm):
    m = copy.deepcopy(warm["m"])
    m.learning = False
    env = copy.deepcopy(warm["env"])
    before = [t.clone() for t in (m.P.live[0].data, m.P.shadow[0], m.F.params.data, m.V.params.data,
                                  m.A.params.data, m.F.gates.data, m.P.m)]
    ach = m.P.ach.clone()
    a_before = m.hF.a.clone()
    play(m, env, warm["t"], 140)                                   # crosses a rollout boundary
    after = (m.P.live[0].data, m.P.shadow[0], m.F.params.data, m.V.params.data,
             m.A.params.data, m.F.gates.data, m.P.m)
    for b, a in zip(before, after):
        assert torch.equal(b, a)
    assert torch.equal(ach, m.P.ach)
    assert not torch.equal(a_before, m.hF.a)                       # homeostasis keeps running
