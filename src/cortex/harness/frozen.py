"""Frozen test, learning off (spec 6.2).

Each (seed, arm) pair restores the checkpoint afresh. Learning is off in P, F,
V, A and the gates; P's shadow, critical period and ACh are frozen. Everything
else keeps running: hidden states, F's gain control, the core, homeostasis,
the regime rule. The button is sampled exactly as in training, never argmax.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..env.pong import Pong
from ..module.agent import Cortex
from ..seeding import env_seed
from ..torch_setup import setup_torch
from .serves import ServeCounter


def play_module_arm(m: Cortex, ck: dict, cfg: Config, seed: int, hidden: bool, steps: int) -> dict:
    m.load_state_dict(ck["module"])
    m.learning = False
    env = Pong(cfg.modules, env_seed(seed), screen=cfg.screen, hidden=hidden,
               pause_frames=cfg.pause_frames, show_junk=cfg.show_junk)
    m.reset(env.reset())                        # frame only (4.13)
    counter = ServeCounter(cfg.modules)
    waits = [[] for _ in range(cfg.modules)]
    was_paused = np.zeros(cfg.modules, bool)
    t = int(ck["t"])                            # the step counter continues from the checkpoint
    for _ in range(steps):
        t += 1
        a = m.act(t)
        x, info = env.step(a)
        m.learn(t, x, a)
        counter.update(info)
        for j in np.flatnonzero(was_paused & ~info["paused"]):
            waits[j].append(float(info["yp"][j]))
        was_paused = info["paused"].copy()
    return {"fresh_hits": counter.fresh_hits.tolist(), "fresh_serves": counter.fresh_serves.tolist(),
            "hits": counter.hits.tolist(), "arrivals": counter.arrivals.tolist(), "waits": waits}


def frozen_test(ck_path: Path, seeds=(995, 996, 997), steps: int = 40_000, device=None, log=print) -> dict:
    setup_torch(2)
    ck = torch.load(ck_path, map_location=device or "cuda", weights_only=False)
    cfg = Config(**ck["module"]["config"])
    if device:
        cfg.device = device
    m = Cortex(cfg)
    out = {"checkpoint": str(ck_path), "t": int(ck["t"]), "screen": cfg.screen, "steps": steps, "arms": {}}
    for seed in seeds:
        for arm in ("shown", "hidden"):
            t0 = time.time()
            r = play_module_arm(m, ck, cfg, seed, arm == "hidden", steps)
            out["arms"].setdefault(arm, {})[seed] = r
            h = np.array(r["fresh_hits"]).sum(1)
            n = np.array(r["fresh_serves"]).sum(1)
            log(f"seed {seed} {arm}: " + " ".join(f"{a}/{b}" for a, b in zip(h, n))
                + f"  ({steps / (time.time() - t0):.1f} st/s)")
    return out
