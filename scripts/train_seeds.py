"""Trains the seeds of docs/SEEDS_PLAN.md one after another. Finished seeds are skipped, so rerun it to continue.

    python scripts/train_seeds.py --budget-min 110

--budget-min is wall time; no seed starts that would not fit, judged by the slowest one so far.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SEEDS = (1, 2, 3, 4)

ap = argparse.ArgumentParser()
ap.add_argument("--budget-min", type=float, required=True)
budget = ap.parse_args().budget_min * 60

t0, slowest = time.monotonic(), 0.0
for s in SEEDS:
    if os.path.exists(os.path.join(ROOT, "runs", f"hard_softargmax_s{s}", "metrics.json")):
        print(f"seed {s}: done before", flush=True)
        continue
    if time.monotonic() - t0 + slowest > budget:
        sys.exit(f"seed {s} does not fit into the time budget; run again to continue")
    t = time.monotonic()
    subprocess.run([sys.executable, "-u", os.path.join(ROOT, "train.py"), "--regime", "hard", "--head", "softargmax",
                    "--epochs", "40", "--bs", "64", "--lr", "0.002", "--seed", str(s)], check=True)
    slowest = max(slowest, time.monotonic() - t)
    print(f"seed {s}: {(time.monotonic() - t) / 60:.1f} min", flush=True)
print("all seeds done")
