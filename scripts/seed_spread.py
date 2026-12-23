"""Every training seed of the soft-argmax CNN against the calibrated OpenCV baseline on the same val images.
Comparison and rule: docs/SEEDS_PLAN.md. Needs data/; writes runs/seed_spread.json.

    python scripts/seed_spread.py
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import common as C                       # noqa: E402
from baseline_v2 import run              # noqa: E402
from model import PoseNet                # noqa: E402
from train import to_batch               # noqa: E402

SEEDS, T_975_DF4, N_BOOT = (0, 1, 2, 3, 4), 2.776445, 10_000


def decide(wins, mean, t_hi, base):
    if mean >= base or len(SEEDS) - wins >= 3:
        return "goes"
    return "stays" if wins == len(SEEDS) and t_hi < base else "weakens"


def folder(seed):
    return os.path.join(ROOT, "runs", "hard_softargmax" + (f"_s{seed}" if seed else ""))


@torch.no_grad()
def cnn_predict(seed, imgs):
    net = PoseNet("softargmax")
    net.load_state_dict(torch.load(os.path.join(folder(seed), "final.pt")))
    net.eval()
    o = np.concatenate([net(to_batch(imgs, np.arange(i, min(i + 256, len(imgs))))[0]).numpy()
                        for i in range(0, len(imgs), 256)]).astype(np.float64)
    return o[:, :2] * C.XY_RANGE, C.vec_to_yaw(o[:, 2:])


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    tr, tr_l, _, _ = run("hard", "train", "sat")
    k = C.fit_radial_scale(tr[:, :2], tr_l[:, :2])
    va, va_l, _, _ = run("hard", "val", "sat")
    assert not np.isnan(tr).any() and not np.isnan(va).any(), "the paired comparison needs every image detected"
    imgs, _, _ = C.load_split(ROOT, "hard", "val")
    gt_xy, gt_yaw = va_l[:, :2], va_l[:, 4]
    dist = lambda xy: np.linalg.norm(xy - gt_xy, axis=1) * 1e3
    base_err = dist(va[:, :2] * k)
    base = C.pose_metrics(va[:, :2] * k, va[:, 2], gt_xy, gt_yaw)
    pick = np.random.default_rng(0).integers(0, len(base_err), (N_BOOT, len(base_err)))
    base_boot = np.median(base_err[pick], axis=1)

    rows, missing = [], [s for s in SEEDS if not os.path.exists(os.path.join(folder(s), "metrics.json"))]
    for s in SEEDS:
        if s in missing:
            continue
        xy, yaw = cnn_predict(s, imgs)
        err = dist(xy)
        lo, hi = np.percentile(base_boot - np.median(err[pick], axis=1), [2.5, 97.5])
        rows.append({"train_seed": s, **C.pose_metrics(xy, yaw, gt_xy, gt_yaw), "lead_mm": base["xy_median_mm"] - float(np.median(err)),
                     "lead_ci95_mm": [float(lo), float(hi)], "win": bool(lo > 0), "share_closer": float((err < base_err).mean())})
        print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in rows[-1].items()})
    out = {"baseline": base, "n_val": len(base_err), "rows": rows, "missing": missing}
    if not missing:
        med = np.array([r["xy_median_mm"] for r in rows])
        half = T_975_DF4 * med.std(ddof=1) / np.sqrt(len(med))
        mean = float(med.mean())
        out.update(mean_mm=mean, sd_mm=float(med.std(ddof=1)), t_ci95_mm=[float(mean - half), float(mean + half)],
                   mean_new_seeds_mm=float(med[1:].mean()), ratio=base["xy_median_mm"] / mean,
                   wins=sum(r["win"] for r in rows),
                   claim=decide(sum(r["win"] for r in rows), mean, mean + half, base["xy_median_mm"]),
                   p95_xy_better_all=all(r["xy_p95_mm"] < base["xy_p95_mm"] for r in rows),
                   p95_yaw_better_all=all(r["yaw_p95_deg"] < base["yaw_p95_deg"] for r in rows))
        print({a: out[a] for a in ("mean_mm", "t_ci95_mm", "ratio", "wins", "claim", "p95_xy_better_all", "p95_yaw_better_all")})
        with open(os.path.join(ROOT, "runs", "seed_spread.json"), "w") as f:
            json.dump(out, f, indent=2)
    else:
        print(f"seeds {missing} are not trained yet: no decision, nothing written")


if __name__ == "__main__":
    main()
