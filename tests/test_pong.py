"""The environment (spec section 3)."""
import numpy as np
import pytest

from cortex.env.pong import Pong, DISH_EDGES
from cortex.harness.serves import ServeCounter, parked_actions
from cortex.seeding import env_seed


def run(env, actions_fn, steps):
    frames, infos = [], []
    for t in range(steps):
        f, info = env.step(actions_fn(t, env))
        frames.append(f)
        infos.append(info)
    return frames, infos


def test_same_seed_same_serves_whatever_the_actions():
    """N14: the serve and junk generators draw every step, whatever happens."""
    a = Pong(4, 123, screen="pixels")
    b = Pong(4, 123, screen="pixels")
    a.reset(), b.reset()
    rng = np.random.Generator(np.random.PCG64(0))
    run(a, lambda t, e: np.zeros(4, int), 3000)
    run(b, lambda t, e: rng.integers(0, 3, 4), 3000)
    assert a.serve_rng.bit_generator.state == b.serve_rng.bit_generator.state
    assert a.junk_rng.bit_generator.state == b.junk_rng.bit_generator.state


def test_miss_noise_pauses_the_game_and_shows_noise():
    """3.4 'a miss, step by step': 20 junk frames, 20 frozen steps, buttons ignored."""
    env = Pong(1, 7, screen="pixels")
    env.reset()
    k = None
    for t in range(2000):
        f, info = env.step([2])
        if info["miss"][0]:
            k = t
            break
    assert k is not None
    yp_at_miss = env.yp[0]
    assert info["junk"][0] and set(np.unique(f[0])) <= {0.0, 1.0} and f[0].mean() > 0.3   # frame k is junk
    assert (env.yb[0], env.xb[0]) == (41.0, 41.0)                                        # already re-served
    serve = (env.yb[0], env.xb[0], env.vy[0], env.vx[0])
    for j in range(1, 20):                                       # frames k+1 .. k+19: junk, frozen
        f, info = env.step([j % 2])                              # buttons do nothing
        assert info["junk"][0] and not info["hit"][0] and not info["miss"][0]
        assert env.yp[0] == yp_at_miss and (env.yb[0], env.xb[0], env.vy[0], env.vx[0]) == serve
    f, info = env.step([0])                                      # frame k+20: the court again
    assert not info["junk"][0] and env.yp[0] == yp_at_miss
    assert (env.yb[0], env.xb[0]) == (41.0, 41.0)
    assert f[0][41:43, 41:43].min() == 1.0                       # the new serve at the centre
    f, info = env.step([0])                                      # play resumes at k+21
    assert env.yp[0] == max(yp_at_miss - 3.0, 0.0)


def test_hit_rule_rows_overlap_and_outgoing_angle():
    env = Pong(3, 1)
    env.reset()
    env.counter[:] = 0
    env.yp[:] = 38.0
    env.xb[:] = 1.5
    env.vx[:] = -2.0
    env.vy[:] = 0.0
    env.yb[:] = np.array([38.0 + 8 - 0.01, 38.0 - 2 + 0.01, 38.0 + 8.0])   # just in, just in, just out
    _, info = env.step([2, 2, 2])
    assert info["hit"].tolist() == [True, True, False]
    assert info["miss"].tolist() == [False, False, True]
    # contact below the centre goes down, at 20 + 40|off| degrees
    off = ((38.0 + 8 - 0.01 + 1) - 42.0) / 5.0
    alpha = np.deg2rad(20 + 40 * min(abs(off), 1.0))
    assert np.isclose(env.vy[0], 2 * np.sin(alpha)) and env.vx[0] > 0 and env.xb[0] == 2.0


def test_contact_checked_on_several_steps():
    """N13: a ball in the paddle column moving left is checked on every step, the miss step included."""
    env = Pong(1, 1)
    env.reset()
    env.yp[:] = 6.0
    env.yb[:] = 20.0
    env.xb[:] = 1.9
    env.vx[:] = -0.5                    # slow, to stay several steps in the column
    env.vy[:] = 0.0
    hits = []
    for _ in range(4):
        _, info = env.step([1])         # paddle moves down 3 px per step towards the ball
        hits.append(bool(info["hit"][0]))
        if info["hit"][0] or info["miss"][0]:
            break
    assert hits[-1] and len(hits) > 1


def test_mirror_symmetry():
    """The game is symmetric under y_b -> 82 - y_b, y_p -> 76 - y_p (u -> -u).

    So a paddle parked at 11 and one parked at 65 play mirror-image games.
    This is why the calibration's best height can come out as 65 instead of 11.
    """
    class Mirror:
        def __init__(self, src):
            self.src = src

        def uniform(self, lo, hi, n):
            return -self.src.uniform(lo, hi, n)

    a = Pong(1, 99, render=False)
    b = Pong(1, 99, render=False)
    b.serve_rng = Mirror(np.random.Generator(np.random.PCG64(99)))
    a.serve_rng = np.random.Generator(np.random.PCG64(99))
    a.reset(), b.reset()
    ta, tb = np.array([11.0]), np.array([65.0])
    for _ in range(20000):
        _, ia = a.step(parked_actions(a.yp, ta))
        _, ib = b.step(parked_actions(b.yp, tb))
        assert ia["hit"][0] == ib["hit"][0] and ia["miss"][0] == ib["miss"][0]
        assert np.isclose(a.yb[0], 82.0 - b.yb[0]) and np.isclose(a.yp[0], 76.0 - b.yp[0])


def test_bars_screen():
    env = Pong(1, 3, screen="bars")
    env.reset()
    env.yp[:] = 38.0
    for d, k in [(-30, 0), (-25, 1), (-6, 2), (-5, 3), (-0.01, 3), (0, 4), (4.99, 4), (5, 5), (12.5, 6), (25, 7)]:
        env.yb[:] = 42.0 + d - 1.0
        env.xb[:] = 41.0
        f = env._render(None)[0]
        lit = np.nonzero(f[:, 0])[0]
        assert lit.min() == 2 + 10 * k and lit.max() == 11 + 10 * k, (d, k)
        assert np.isclose(f[lit[0], 0], 0.1 + 0.9 * (1 - 41.0 / 82.0)) and (f[lit[0]] == f[lit[0], 0]).all()
    assert len(DISH_EDGES) == 7


def test_pixel_screen_and_hidden_arms():
    env = Pong(1, 3, screen="pixels")
    env.reset()
    env.yp[:] = 10.4
    env.yb[:] = 50.5       # rint -> 50 (ties to even)
    env.xb[:] = 30.0
    f = env._render(None)[0]
    assert f[10:18, 0:2].all() and f[:10, :2].sum() == 0 and f[18:, :2].sum() == 0
    assert f[50:52, 30:32].all() and f.sum() == 16 + 4
    env.hidden = True
    assert env._render(None)[0].sum() == 16
    bars = Pong(1, 3, screen="bars", hidden=True)
    bars.reset()
    assert bars._render(None).sum() == 0


def test_fresh_serves_counted_after_misses_only():
    c = ServeCounter(1)
    seq = [("miss", 10.0), ("hit", 50.0), ("miss", 30.0), ("miss", 60.0), ("hit", 20.0)]
    for kind, y in seq:
        c.update({"hit": np.array([kind == "hit"]), "miss": np.array([kind == "miss"]), "contact": np.array([y])})
    # first arrival isn't counted; fresh = arrivals after a miss: hit@50 (lower), miss@60 (lower), hit@20 (upper)
    assert c.fresh_serves.tolist() == [[1, 2]] and c.fresh_hits.tolist() == [[1, 1]]
