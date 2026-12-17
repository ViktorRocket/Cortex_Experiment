"""Record a trained module playing, frozen, for the demo video (demo/render.py draws it).

    .venv/Scripts/python.exe demo/record.py                          # R1 bars at 500k, the typical module
    .venv/Scripts/python.exe demo/record.py --run R2_pixels --module 1

The checkpoint is loaded exactly as in the frozen test (spec 6.2): learning off, everything
else running, the button sampled as in training. The game runs on a serve stream used neither
in training (300) nor in the frozen test (995-997): env seed 2026.

Which module: by default the one whose frozen-test score is closest to the 4 modules' pooled
score (from reports/<run>_<step>_judgement.json), so the video shows a typical module, not
the best one.

Saved per step, for the chosen module only: its whole com string (float16), the hidden state
of its 32 A cells, the vote probabilities, R, and the game state. The game state goes to the
recording only; nothing here is fed back into the module.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from cortex.config import Config
from cortex.env.pong import Pong
from cortex.module.agent import Cortex
from cortex.module.comstring import CHEMICALS
from cortex.seeding import env_seed
from cortex.torch_setup import setup_torch

ROOT = Path(__file__).resolve().parents[1]
HEAVY_ROOT = Path(os.environ.get("CORTEX_HEAVY_ROOT", r"D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework"))
GAME_KEYS = ("a", "hit", "miss", "junk", "paused", "yp", "yb", "xb")


def typical_module(report: Path) -> tuple[int, dict]:
    """The module whose frozen-test score (shown arm) is closest to the pooled score; ties to the lowest."""
    j = json.loads(report.read_text(encoding="utf-8"))
    play = j["play"]
    mods = play["modules"]
    k = min(range(len(mods)), key=lambda i: (abs(mods[i]["shown"] - play["pooled"]), i))
    die = j.get("die_pooled")
    return k, {"shown": mods[k]["shown"], "n_shown": mods[k]["n_shown"], "pooled": play["pooled"],
               "pooled_n": play["pooled_n"], "best_parked": play["best_parked"], "die": die,
               "all_shown": [m["shown"] for m in mods], "rule": "closest to pooled"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="R1_bars")
    ap.add_argument("--ckpt-step", type=int, default=500_000)
    ap.add_argument("--module", type=int, default=None, help="default: the typical module (see above)")
    ap.add_argument("--env-seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=8_000, help="8,000 steps = 400 s of game time at 20 steps/s")
    ap.add_argument("--heavy-root", default=str(HEAVY_ROOT))
    args = ap.parse_args()

    heavy = Path(args.heavy_root)
    ck_path = heavy / "runs" / args.run / "checkpoints" / f"ck_{args.ckpt_step:07d}.pt"
    report = ROOT / "reports" / f"{args.run}_{args.ckpt_step}_judgement.json"
    score = None
    if args.module is None:
        k, score = typical_module(report)
    else:
        k = args.module
        if report.exists():
            score = typical_module(report)[1]
            j = json.loads(report.read_text(encoding="utf-8"))["play"]["modules"][k]
            score.update({"shown": j["shown"], "n_shown": j["n_shown"], "rule": "chosen by hand"})
    out = heavy / "demo" / f"{args.run}_{args.ckpt_step}_m{k}_seed{args.env_seed}"
    out.mkdir(parents=True, exist_ok=True)

    setup_torch(2)
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    cfg = Config(**ck["module"]["config"])
    m = Cortex(cfg)
    m.load_state_dict(ck["module"])
    m.learning = False
    env = Pong(cfg.modules, env_seed(args.env_seed), screen=cfg.screen, hidden=False,
               pause_frames=cfg.pause_frames, show_junk=cfg.show_junk)
    m.reset(env.reset())
    lay = m.layout
    T = args.steps
    print(f"recording module {k} of {args.run} at {int(ck['t']):,}, env seed {args.env_seed}, {T:,} steps -> {out}")

    S = np.lib.format.open_memmap(out / "string.npy", mode="w+", dtype=np.float16, shape=(T, lay.L))
    hA = np.zeros((T, cfg.a_cells, cfg.hidden), np.float16)
    probs = np.zeros((T, cfg.n_buttons), np.float32)
    R = np.zeros(T, np.float32)
    game = {key: np.zeros(T, np.float32) for key in GAME_KEYS}
    a_sl = slice(k * cfg.a_cells, (k + 1) * cfg.a_cells)
    t = int(ck["t"])
    t0 = time.time()
    for i in range(T):
        t += 1
        a = m.act(t)
        # the decoder's own probabilities (4.10): mean vote over the A cells, tempered softmax
        z = m.S.read[k, lay.sl("outputs")].view(cfg.a_cells, cfg.n_buttons).mean(dim=0)
        probs[i] = torch.softmax(z / float(m.core.temp[k]), dim=0).cpu().numpy()
        hA[i] = m.A.h[a_sl, 0].cpu().numpy()
        x, info = env.step(a)
        log = m.learn(t, x, a)
        S[i] = m.S.write[k].cpu().numpy()
        R[i] = log["R"][k]
        for key in GAME_KEYS:
            game[key][i] = info[key][k]
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1:>6,} steps  ({(i + 1) / (time.time() - t0):.0f} steps/s)", flush=True)
    S.flush()
    np.savez_compressed(out / "arrays.npz", hA=hA, probs=probs, R=R, **game)
    meta = {"run": args.run, "checkpoint": str(ck_path), "t": int(ck["t"]), "module": k, "env_seed": args.env_seed,
            "steps": T, "screen": cfg.screen, "steps_per_second_game": 20,
            "starts": dict(lay.starts), "sizes": dict(lay.sizes), "L": lay.L, "chemicals": list(CHEMICALS),
            "cells": {"P1": 169, "P2": 36, "P3": 9, "F": cfg.f_cells, "V": cfg.v_cells, "A": cfg.a_cells},
            "axon": cfg.axon, "hidden": cfg.hidden, "f_drivers": cfg.f_drivers, "n_buttons": cfg.n_buttons,
            "pause_frames": cfg.pause_frames, "score": score}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    hits, misses = int(game["hit"].sum()), int(game["miss"].sum())
    print(f"done in {time.time() - t0:.0f} s: {hits} hits, {misses} misses ({hits / max(hits + misses, 1):.1%})")


if __name__ == "__main__":
    main()
