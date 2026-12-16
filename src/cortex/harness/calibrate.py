"""Environment calibration (spec 6.4) and the module-free test arms (6.2).

The die and the parked paddles here are the same players, on the same seeds
and environments, as the die and parked arms of the frozen test.
"""
from __future__ import annotations

import numpy as np

from ..env.pong import Pong
from ..seeding import die_seed, env_seed, numpy_generator
from .serves import (PARKED_COPIES, PARKED_TARGETS, ServeCounter, parked_actions,
                     tracker_actions)

TEST_SEEDS = (995, 996, 997)
TEST_STEPS = 40_000

# 6.4 reference: parked curve, 3 seeds pooled, % of fresh serves
REF_PARKED = {0: 17.2, 2: 19.6, 5: 21.6, 8: 21.0, 11: 23.3, 14: 22.2, 17: 19.6, 20: 18.4,
              23: 12.7, 26: 5.4, 29: 1.8, **{h: 0.0 for h in (32, 35, 38, 41, 44)},
              47: 1.7, 50: 5.3, 53: 13.3, 56: 18.9, 59: 20.6, 62: 21.7, 65: 22.7, 68: 20.5,
              71: 20.2, 74: 20.0, 76: 17.5}


def _play(env: Pong, policy, steps: int) -> ServeCounter:
    env.reset()
    counter = ServeCounter(env.G)
    for _ in range(steps):
        a = policy(env)
        _, info = env.step(a)
        counter.update(info)
    return counter


def die_arm(seed: int, steps: int = TEST_STEPS, pause_frames=20, show_junk=True) -> ServeCounter:
    env = Pong(4, env_seed(seed), render=False, pause_frames=pause_frames, show_junk=show_junk)
    rng = numpy_generator(die_seed(seed))
    return _play(env, lambda e: rng.integers(0, 3, e.G), steps)


def parked_arm(seed: int, steps: int = TEST_STEPS, pause_frames=20, show_junk=True) -> ServeCounter:
    targets = np.repeat(np.array(PARKED_TARGETS), PARKED_COPIES)     # 108 games, target-major
    env = Pong(len(targets), env_seed(seed), render=False, pause_frames=pause_frames, show_junk=show_junk)
    return _play(env, lambda e: parked_actions(e.yp, targets), steps)


def tracker_arm(seed: int, steps: int = TEST_STEPS) -> ServeCounter:
    env = Pong(4, env_seed(seed), render=False)
    return _play(env, lambda e: tracker_actions(e.yp, e.yb), steps)


def parked_by_height(counter: ServeCounter) -> dict:
    """Per target height: (fresh hits, fresh serves, hits by half, serves by half), copies pooled."""
    out = {}
    h = counter.fresh_hits.reshape(len(PARKED_TARGETS), PARKED_COPIES, 2).sum(axis=1)
    n = counter.fresh_serves.reshape(len(PARKED_TARGETS), PARKED_COPIES, 2).sum(axis=1)
    for i, tgt in enumerate(PARKED_TARGETS):
        out[int(tgt)] = {"hits": int(h[i].sum()), "serves": int(n[i].sum()),
                         "hits_half": h[i].tolist(), "serves_half": n[i].tolist()}
    return out


def best_parked_out_of_sample(parked: dict) -> dict:
    """6.2: for each seed, the height with the best pooled rate on the other two seeds
    (ties to the lowest top edge), scored on this seed; pooled over the seeds."""
    seeds = sorted(parked)
    hits = serves = 0
    chosen = {}
    for s in seeds:
        others = [o for o in seeds if o != s]
        best, best_rate = None, -1.0
        for tgt in sorted(parked[s]):
            hh = sum(parked[o][tgt]["hits"] for o in others)
            nn = sum(parked[o][tgt]["serves"] for o in others)
            rate = hh / nn if nn else 0.0
            if rate > best_rate:                      # strict: ties keep the lower top edge
                best, best_rate = tgt, rate
        chosen[s] = best
        hits += parked[s][best]["hits"]
        serves += parked[s][best]["serves"]
    return {"chosen": chosen, "hits": hits, "serves": serves, "rate": hits / serves if serves else float("nan")}


def calibrate(seeds=TEST_SEEDS, steps=TEST_STEPS, log=print) -> dict:
    res = {"seeds": list(seeds), "steps": steps, "die": {}, "parked": {}, "tracker": {}}
    for s in seeds:
        d = die_arm(s, steps)
        res["die"][s] = {"fresh_hits": d.fresh_hits.sum(1).tolist(), "fresh_serves": d.fresh_serves.sum(1).tolist()}
        p = parked_arm(s, steps)
        res["parked"][s] = parked_by_height(p)
        t = tracker_arm(s, steps)
        res["tracker"][s] = {"hits": int(t.hits.sum()), "arrivals": int(t.arrivals.sum()),
                             "fresh_serves": int(t.fresh_serves.sum())}
        log(f"seed {s}: die {d.fresh_hits.sum()}/{d.fresh_serves.sum()}  "
            f"tracker {t.hits.sum()}/{t.arrivals.sum()}")
    res["checks"] = check(res)
    return res


def check(res: dict) -> dict:
    """The four pass tolerances of 6.4, plus the diagnostic rows."""
    seeds = res["seeds"]
    die_h = sum(sum(res["die"][s]["fresh_hits"]) for s in seeds)
    die_n = sum(sum(res["die"][s]["fresh_serves"]) for s in seeds)
    die_rate = 100.0 * die_h / die_n
    per_die = []
    for i in range(4):
        h = sum(res["die"][s]["fresh_hits"][i] for s in seeds)
        n = sum(res["die"][s]["fresh_serves"][i] for s in seeds)
        per_die.append(100.0 * h / n)

    curve, worst = {}, 0.0
    for tgt in REF_PARKED:
        h = sum(res["parked"][s][tgt]["hits"] for s in seeds)
        n = sum(res["parked"][s][tgt]["serves"] for s in seeds)
        curve[tgt] = {"rate": 100.0 * h / n, "ref": REF_PARKED[tgt], "n": n,
                      "per_seed_serves": [res["parked"][s][tgt]["serves"] for s in seeds]}
        worst = max(worst, abs(curve[tgt]["rate"] - REF_PARKED[tgt]))
    mid_zero = all(curve[t]["rate"] == 0.0 for t in (32, 35, 38, 41, 44))
    tr_h = sum(res["tracker"][s]["hits"] for s in seeds)
    tr_n = sum(res["tracker"][s]["arrivals"] for s in seeds)

    best_per_seed = {}
    for s in seeds:
        rates = {t: (v["hits"] / v["serves"] if v["serves"] else 0.0) for t, v in res["parked"][s].items()}
        b = max(sorted(rates), key=lambda t: rates[t])
        best_per_seed[s] = {"height": b, "rate": 100.0 * rates[b]}
    one_half_zero = all(
        min(v["hits_half"]) == 0 for s in seeds for v in res["parked"][s].values())

    return {
        "die_pooled_pct": die_rate, "die_n": die_n, "per_die_pct": per_die,
        "die_pass": abs(die_rate - 13.7) <= 1.5,
        "parked_curve": curve, "parked_worst_dev_pts": worst, "parked_pass": worst <= 2.0,
        "midcourt_zero_pass": mid_zero,
        "tracker_pct": 100.0 * tr_h / tr_n, "tracker_pass": tr_h == tr_n,
        "diag_best_parked_per_seed": best_per_seed,
        "diag_any_parked_zero_in_one_half": one_half_zero,
        "best_parked_out_of_sample": best_parked_out_of_sample(res["parked"]),
    }
