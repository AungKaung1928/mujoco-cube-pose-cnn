"""How many pixels does the cube cover? Counted on the `easy` val renders, next to two pinhole predictions.

docs/RESULTS.md argues that averaging over the silhouette's N pixels shrinks the one-pixel quantisation by
about sqrt(N). N was written down as "roughly 480", which is the cube's footprint at the plane of its
CENTRE (common.px_per_m). The camera sees the TOP face, 3 cm nearer, and part of the side walls.

    python scripts/silhouette_pixels.py        # needs data/easy; writes runs/silhouette_pixels.json

Red mask = the one test_gen.py uses (R - G > 60); `easy` has a plain table, so nothing else is red.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import common as C  # noqa: E402


def predictions(size=128):
    """Footprint in px^2 at the cube-centre plane and at the top face (pinhole, cube seen from straight above)."""
    side_m = 2 * C.CUBE_HALF
    centre = side_m * C.px_per_m(size)
    top = centre * (C.CAM_HEIGHT - C.CUBE_HALF) / (C.CAM_HEIGHT - 2 * C.CUBE_HALF)
    return centre ** 2, top ** 2


def count(imgs):
    return ((imgs[..., 0].astype(np.int16) - imgs[..., 1]) > 60).reshape(len(imgs), -1).sum(1)


if __name__ == "__main__":
    imgs, _, meta = C.load_split(ROOT, "easy", "val")
    n = count(np.asarray(imgs))
    centre, top = predictions(meta["img_size"])
    mmpx = 1000 / C.px_per_m(meta["img_size"])
    out = {"regime": "easy", "split": "val", "images": int(len(n)), "mask": "R - G > 60 (test_gen.py)",
           "pixels": {"min": int(n.min()), "median": float(np.median(n)), "mean": round(float(n.mean()), 1), "max": int(n.max())},
           "pinhole_px2": {"at_cube_centre_plane": round(centre, 1), "top_face": round(top, 1)},
           "mm_per_px": round(mmpx, 4),
           "sqrt_n_floor_mm": {"with_480": round(mmpx / math.sqrt(480), 4), "with_median": round(mmpx / math.sqrt(float(np.median(n))), 4)}}
    with open(os.path.join(ROOT, "runs", "silhouette_pixels.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))
