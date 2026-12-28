"""The half-pixel correction of 2026-12-23 in numbers: the calibrated OpenCV baseline before and after it.

"Before" is today's detection with OpenCV's pixel index used as an image-edge coordinate, which is the old code: every
position moves by half a pixel in u and in v. The radial scale is fitted again on the train split in both cases.

    python scripts/half_pixel_check.py        # needs data/, about 10 s; writes runs/half_pixel.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import common as C  # noqa: E402
from baseline_cv import predict  # noqa: E402


def detect(regime, split, method):
    imgs, labels, meta = C.load_split(ROOT, regime, split)
    p = [predict(np.ascontiguousarray(im), method, meta["img_size"]) for im in imgs]
    ok = np.array([x is not None for x in p])
    return np.array([x for x in p if x is not None]), labels[ok], meta["img_size"]


def score(p, shift, k, labels):
    xy = (p[:, :2] + shift) * k
    m = C.pose_metrics(xy, p[:, 2], labels[:, :2], labels[:, 4])
    signed = 1000 * (xy - labels[:, :2]).mean(0)
    return {"xy_median_mm": m["xy_median_mm"], "xy_p95_mm": m["xy_p95_mm"], "signed_mean_mm": signed.tolist(), "k": k}


def half_pixel(size):
    """World shift from reading pixel index i as the coordinate i instead of i + 0.5."""
    return np.subtract(C.pixel_to_world(0.0, 0.0, size), C.pixel_to_world(0.5, 0.5, size))


if __name__ == "__main__":
    out = {}
    for regime, method in (("hard", "red"), ("hard", "sat"), ("easy", "sat")):
        va, va_l, size = detect(regime, "val", method)
        fit = detect(regime, "train", method) if method == "sat" else None
        for when, shift in (("before", half_pixel(size)), ("after", np.zeros(2))):
            out.setdefault(f"{regime}_{method}", {})[when] = score(va, shift, 1.0, va_l)
            if fit:
                k = float(C.fit_radial_scale(fit[0][:, :2] + shift, fit[1][:, :2]))
                out.setdefault(f"{regime}_{method}_calibrated", {})[when] = score(va, shift, k, va_l)
    with open(os.path.join(ROOT, "runs", "half_pixel.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for name, r in out.items():
        for when in ("before", "after"):
            x = r[when]
            print(f"{name:<22} {when:<6} {x['xy_median_mm']:.2f} / {x['xy_p95_mm']:.2f} mm   signed x, y "
                  f"{x['signed_mean_mm'][0]:+.2f} {x['signed_mean_mm'][1]:+.2f}   k {x['k']:.4f}")
