"""Frozen test of a checkpoint plus the pass marks of section 7.

Usage:
  python scripts/judge.py --run R1_bars --mark R1 [--ckpt-step 500000] [--steps 40000]
Writes reports/<run>_<step>_judgement.json. The die and parked arms come from
the environment calibration (same seeds, same players, same environments).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from cortex.harness.aversion import judged_aversion, summaries
from cortex.harness.calibrate import best_parked_out_of_sample, die_arm, parked_arm, parked_by_height
from cortex.harness.frozen import frozen_test
from cortex.harness.judge import judge_r1, judge_r2, play_marks
from cortex.harness.trace import load_trace

HEAVY_ROOT = Path(os.environ.get("CORTEX_HEAVY_ROOT", r"D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mark", choices=["R1", "R2"], required=True)
    ap.add_argument("--ckpt-step", type=int, default=500_000)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--aversion-from", type=int, default=405_000)
    ap.add_argument("--aversion-to", type=int, default=500_000)
    ap.add_argument("--heavy-root", default=str(HEAVY_ROOT))
    args = ap.parse_args()
    heavy = Path(args.heavy_root) / "runs" / args.run
    ck = heavy / "checkpoints" / f"ck_{args.ckpt_step:07d}.pt"
    seeds = (995, 996, 997)
    t0 = time.time()

    print("die and parked arms ...")
    parked, die = {}, {}
    for s in seeds:
        parked[s] = parked_by_height(parked_arm(s, args.steps))
        d = die_arm(s, args.steps)
        die[s] = {"fresh_hits": d.fresh_hits.sum(1).tolist(), "fresh_serves": d.fresh_serves.sum(1).tolist()}
    best = best_parked_out_of_sample(parked)

    print(f"frozen test of {ck.name} ...")
    frozen = frozen_test(ck, seeds, args.steps)
    play = play_marks(frozen, best)

    tr = load_trace(heavy / "trace", t_max=args.ckpt_step)
    summ = summaries(tr["R"], tr["hit"] > 0, tr["miss"] > 0, tr["steps"])
    av = judged_aversion(summ, args.aversion_from, args.aversion_to)
    first_block = next((s["aversion"] for s in summ if s["t"] == 5000), None)
    verdict = judge_r1(play, av) if args.mark == "R1" else judge_r2(play, av)

    die_h = sum(sum(die[s]["fresh_hits"]) for s in seeds)
    die_n = sum(sum(die[s]["fresh_serves"]) for s in seeds)
    rep = {"run": args.run, "checkpoint": str(ck), "mark": args.mark, "verdict": verdict, "play": play,
           "aversion_judged": av, "aversion_window": [args.aversion_from, args.aversion_to],
           "aversion_first_block": first_block, "die_pooled": die_h / die_n, "die_n": die_n,
           "best_parked": best, "frozen": frozen, "aversion_summaries": summ,
           "minutes": (time.time() - t0) / 60}
    out = Path("reports") / f"{args.run}_{args.ckpt_step}_judgement.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({"verdict": verdict, "pooled": play["pooled"], "best_parked": best["rate"],
                      "z_vs_parked": play["z_pooled_vs_parked"],
                      "modules": [{k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}
                                  for m in play["modules"]],
                      "aversion": av, "first_block_aversion": first_block}, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
