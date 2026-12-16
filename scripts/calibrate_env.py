"""Environment calibration (spec 6.4). Run before any training.

Usage: python scripts/calibrate_env.py [--out reports/calibration.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cortex.harness.calibrate import calibrate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/calibration.json")
    ap.add_argument("--steps", type=int, default=40_000)
    args = ap.parse_args()
    t0 = time.time()
    res = calibrate(steps=args.steps)
    c = res["checks"]
    print(f"die pooled {c['die_pooled_pct']:.2f}% (n {c['die_n']}), per die "
          + ", ".join(f"{x:.1f}" for x in c["per_die_pct"]) + f"  pass={c['die_pass']}")
    print(f"parked worst deviation {c['parked_worst_dev_pts']:.2f} pts  pass={c['parked_pass']}")
    print(f"mid-court 0%  pass={c['midcourt_zero_pass']}")
    print(f"tracker {c['tracker_pct']:.2f}%  pass={c['tracker_pass']}")
    print("parked curve (rate / ref / n):")
    for t, v in c["parked_curve"].items():
        print(f"  {t:3d}: {v['rate']:5.1f} / {v['ref']:5.1f}  n={v['n']}  per seed {v['per_seed_serves']}")
    print("best parked per seed:", c["diag_best_parked_per_seed"])
    print("any parked 0% in one half:", c["diag_any_parked_zero_in_one_half"])
    print("best parked out of sample:", c["best_parked_out_of_sample"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
