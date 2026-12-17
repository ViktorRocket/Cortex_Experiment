"""Launch or resume a training run.

Usage:
  python scripts/train.py --plan configs/r1_bars.yaml [--resume] [--set steps=6000 name=smoke]
Light outputs: runs/<name>/ ; heavy outputs: <heavy root>/runs/<name>/
Stop cleanly: create the file runs/<name>/STOP (checked every 100 steps).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from cortex.config import load_config
from cortex.harness.train import train

# Where checkpoints and traces go (about 25 GB for R1 + R2). Set CORTEX_HEAVY_ROOT to move it.
HEAVY_ROOT = Path(os.environ.get("CORTEX_HEAVY_ROOT", r"D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, key=value (YAML values)")
    ap.add_argument("--heavy-root", default=str(HEAVY_ROOT))
    args = ap.parse_args()
    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    cfg = load_config(args.plan, **over)
    run_dir = Path("runs") / cfg.name
    heavy = Path(args.heavy_root) / "runs" / cfg.name
    train(cfg, run_dir, heavy, resume=args.resume)


if __name__ == "__main__":
    main()
