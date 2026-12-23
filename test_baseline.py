"""The OpenCV baseline on drawn blocks whose centre is known exactly, without a renderer.

OpenCV reports contour points as pixel indices: the middle of pixel i is i. common.py
measures from the image edge: the middle of pixel i is i + 0.5. Mixing the two shifts
every estimate by half a pixel (1.36 mm) in u and in v.

Run:  python test_baseline.py
"""
import numpy as np

import common as C
from baseline_cv import MASKS, predict

SIZE = 128
FAILED = []

for method in MASKS:
    # (first column, first row, side): the block covers columns u0 .. u0+side-1, so its edges are u0 and u0+side
    for u0, v0, side in ((54, 54, 20), (30, 71, 22), (80, 25, 21)):
        img = np.full((SIZE, SIZE, 3), 128, np.uint8)          # grey table
        img[v0:v0 + side, u0:u0 + side] = (200, 20, 20)        # red block: both masks see it
        want = C.pixel_to_world(u0 + side / 2, v0 + side / 2, SIZE)
        got = predict(img, method, SIZE)
        err_px = np.inf if got is None else np.abs(np.subtract(got[:2], want)).max() * C.px_per_m(SIZE)
        ok = err_px < 1e-3
        print(f"  {'ok  ' if ok else 'FAIL'}  {method}: block centred at ({u0 + side / 2}, {v0 + side / 2}) px, "
              f"error {err_px:.3f} px")
        if not ok:
            FAILED.append((method, u0, v0, side))

print(f"\n{len(FAILED)} FAILED" if FAILED else "\nall blocks found at their centre")
raise SystemExit(1 if FAILED else 0)
