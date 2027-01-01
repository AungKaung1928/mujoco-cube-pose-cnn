# mujoco-cube-pose-cnn: full write-up

Key points, steps, task definition, full results and the measured environment behind the short [README](../README.md). `test_readme.py` checks the numbers against `runs/*/metrics.json`.

### Key points

- **A wrong prior fails silently; a better prior fixes it.** "The cube is red" detects only 10.9% of `hard` while its error on the survivors looks unchanged (3.22 mm); swapping to "most saturated thing on a near-grey table" detects 100% at 3.19 mm, so robustness to appearance randomisation was free and classical — it is not what justified the CNN.
- **Most of the CNN's apparent win was calibration, not perception.** The v1 baseline carried a systematic +3.08 mm radial bias (an overhead camera sees the cube's side walls); one scalar `k = 0.952` fit on the train split removes most of it and takes the baseline from 3.19 mm to 0.76 mm — 93% of the gap to the CNN, closed by a single number.
- **The CNN's lead is small: 1.3x in median position, and clear only in the yaw tail.** It reaches 0.59 mm against 0.76 mm. The calibrated baseline's median yaw error (0.19 deg) is slightly better than the CNN's (0.21 deg), but its p95 is 1.66 deg against 0.66 deg and p95 position is 1.52 mm against 1.32 mm. These are the numbers of the published network; four more training seeds keep the lead ([Training seeds](#training-seeds)).
- **The architectural prior beat the parameter count.** The spatial soft-argmax head (27k params, 0.36 ms) reaches 0.59 mm with a better tail than the generic flatten head (130k params, 1.47 ms, 0.75 mm) — 5x smaller, more accurate, and faster (4.1x in PyTorch on 8 threads, 1.2x on one). The flatten head only ties the calibrated baseline on the median (0.75 against 0.76 mm) and is worse at p95 (2.00 against 1.52 mm).
- **ONNX Runtime halves the time or better, and classical is still faster.** Identical weights (max abs diff `6.6e-7`) run at 0.36 ms in PyTorch eager on 8 threads, 0.22 ms in ONNX Runtime on one thread and 0.13 ms on eight: 2.8x on equal terms at eight threads, 2.1x at one (PyTorch 0.47 ms); the OpenCV baseline still needs only 0.044 ms, so its speed advantage shrinks from 8.2x to 5.0x — if 0.8 mm is inside tolerance, the CNN is the wrong engineering choice.
- **INT8 hurts this regressor; keeping the soft-argmax in fp32 recovers most of it (negative result).** Static INT8 (`quantize_int8.py`: QDQ, MinMax, per-channel, 200 train images; ORT 1.23.2, 1 thread, `runs/hard_softargmax/int8_report*.json`) moves median xy error from 0.587 to 1.031 mm, worse than the calibrated OpenCV baseline (0.76 mm), and radial bias from -0.02 to -0.70 mm: on average estimates are pulled toward the image centre (mechanism not pinned down: `int8_mechanism.py` simulates uint8 inside the head only, in PyTorch: logits 0.605 mm, probability map 0.668 mm, both 0.695 mm and bias -0.11 mm, far from the whole graph's numbers). Keeping only the soft-argmax nodes in fp32 gives 0.683 mm and bias -0.08 mm; also the keypoint conv, 0.657 mm; the rest of the INT8 network still costs about 0.07–0.10 mm. Narrower exclusions do not do it: the Softmax node alone in fp32 gives 1.030 mm, the expectation ops alone (Mul, ReduceSum) 0.847 mm and bias -0.40 mm; the probability map has to stay float from the softmax through the expectation. 16-bit activations with INT8 weights (`--act16`) confirm it, 0.608 mm and bias -0.10 mm, but run at 0.453 ms against fp32's 0.224 ms, twice the fp32 time: a diagnosis, not a deployment. For 0.221 → 0.182 ms model time and 119 → 60 KB, this regressor stays fp32; the detector next door loses 0.0010 mAP to the same recipe.


## Steps

- [x] **1. Data.** `gen_dataset.py` renders randomised scenes and writes labels straight
      from the simulator state. `view_dataset.py` draws the labels back onto the images
      through the analytic overhead projection — if the markers miss the cubes, the label
      convention is wrong and nothing downstream means anything.
- [x] **2. Classical baseline.** `baseline_cv.py`: HSV threshold -> morphological open ->
      largest contour -> centroid + `minAreaRect`. Two different hand-written thresholds,
      so that "classical CV fails" cannot be blamed on one badly chosen prior.
- [x] **3. CNN regression.** `model.py` + `train.py`. One conv trunk, two heads: a generic
      flatten head, and a spatial soft-argmax keypoint head. CPU only, ~4 min per run.
- [x] **4. Fair baseline.** `baseline_v2.py` refits the classical method with one scalar
      calibrated on the *train* split, so both methods have seen the same labels.
- [x] **5. ONNX export.** `export_onnx.py` exports, then *proves* the export: max abs
      output diff vs PyTorch, plus the full task metrics recomputed through
      `onnxruntime`. A graph can be numerically close and still have a wrong output
      order or a dropped layer, so the file existing is not the finish line.

Block 1 complete. Every row below is a measurement, not an estimate.

**Correction, 2026-09-06.** The first version of `train.py` kept the epoch with the
lowest *val* error and reported that epoch's val numbers — a small leak: the split
you select on cannot also be the split you report on. Two of the three runs had
already settled on the final epoch (40), so their numbers are unchanged. The third
(`easy` / soft-argmax, which had picked epoch 38) was retrained with the fixed
script, which reports the **final** epoch and selects on nothing; its row below is
the new number — 0.48 mm against 0.47 before, so the leak cost nothing measurable,
which is the point of checking rather than assuming. Block 2 took the lesson further and holds out a tune split from
*train* so val is touched exactly once.


**Correction, 2026-12-23.** A review found that `baseline_cv.py` mixed two pixel
conventions. OpenCV gives the middle of pixel `i` as `i`; `common.py` measures from the
image edge, where it is `i + 0.5`. Every OpenCV position was therefore half a pixel
(1.36 mm) off in `u` and in `v`. The CNN and its labels use `common.py` only and are not
affected; nothing was retrained. The radial-bias metric could not show the error: a constant
shift moves cubes on one side outward and on the other side inward, so it averages out. The
signed error per axis shows it (-1.29 and +1.27 mm before, under 0.03 mm after, v2 on
`hard`; both columns below come from `runs/half_pixel.json`, `scripts/half_pixel_check.py`). `test_baseline.py` now checks the baseline on drawn blocks with a known centre.
Yaw and detection are unchanged, because neither uses the position.

| `val`, median / p95 xy | before | after |
|---|---|---|
| fixed red hue, hard | 3.48 / 6.07 mm | 3.22 / 5.21 mm |
| saturation, hard | 3.41 / 5.57 mm | 3.19 / 4.24 mm |
| calibrated (v2), hard | 1.91 / 2.89 mm | 0.76 / 1.52 mm |
| calibrated (v2), easy | 1.94 / 2.84 mm | 0.75 / 1.43 mm |
| CNN lead over v2, hard | 3.3x | 1.3x |

The old `easy` saturation row (3.54 / 5.54 mm) had no run file and did not reproduce even
with the old code (3.60 / 5.70 mm, `runs/half_pixel.json`). Both `easy` OpenCV rows now have tracked run files.

Two dataset regimes, one model, one classical baseline, four measurements.

| regime | appearance | expectation |
|---|---|---|
| `easy` | fixed cube colour, fixed light | colour-threshold baseline should win or tie |
| `hard` | random cube hue, random light position and intensity, random table shade | baseline should degrade, CNN should not |

## Task definition

- **Position** `(x, y)` in metres, cube centre, table frame. Sampled in `+-0.075 m`.
- **Yaw** is only observable **modulo 90 degrees** — a square top face looks identical at
  5 deg and 95 deg. So the network predicts `(sin 4t, cos 4t)`, not degrees. Regressing raw
  degrees puts a discontinuity at the range boundary and the model learns to hedge in the
  middle of it. `minAreaRect` has exactly the same ambiguity, so both methods are scored
  under the same convention.
- **Camera** is overhead and parallel to the table, so pixel <-> world is exactly affine:
  `367.9 px/m`, i.e. **1 px = 2.72 mm**.

**Correction to an earlier claim in this file.** 2.72 mm/px was written down as a hard
floor. It is not. It bounds a *single-pixel* measurement; the cube covers about 580
silhouette pixels (562 to 608 on the 2000 `easy` val renders, median 584,
`runs/silhouette_pixels.json`), and averaging over them shrinks the quantisation term by about
`sqrt(N)` — a ~0.11 mm aggregate floor, not 2.72 mm. (Corrected 2026-12-24: this said
"roughly 480" pixels and ~0.12 mm. 487 is the cube's footprint at the plane of its centre;
the camera sees the top face, 3 cm nearer, which alone is 565 px, plus a rim of side wall.) Both the calibrated baseline
(0.76 mm) and the CNN (0.59 mm) legitimately sit below one pixel. Sub-pixel accuracy from
a many-pixel object is expected, not a bug. Reasoning about a floor from the wrong unit of
measurement is how a real result gets thrown away as an error.



## Results

`val` split, n=2000, independent seed stream. All rows scored by the same
`common.pose_metrics`, so the numbers are directly comparable.

| method | params | regime | detect | median xy | p95 xy | median yaw | p95 yaw | radial bias | latency |
|---|---|---|---|---|---|---|---|---|---|
| OpenCV, fixed red hue | 0 | `hard` | **10.9%** | 3.22 mm | 5.21 | 0.19 deg | 1.24 | +3.11 mm | 0.05 ms |
| OpenCV, saturation | 0 | `easy` | 100% | 3.30 mm | 4.37 | 0.18 deg | 1.50 | +3.17 mm | – |
| OpenCV, saturation | 0 | `hard` | 100% | 3.19 mm | 4.24 | 0.19 deg | 1.66 | +3.08 mm | 0.04 ms |
| **v2** OpenCV + 1 calibrated scalar | 1 | `easy` | 100% | 0.75 mm | 1.43 | 0.18 deg | 1.50 | +0.17 mm | – |
| **v2** OpenCV + 1 calibrated scalar | 1 | `hard` | 100% | 0.76 mm | 1.52 | 0.19 deg | 1.66 | +0.15 mm | 0.04 ms |
| CNN, flatten head | 130k | `hard` | 100% | 0.75 mm | 2.00 | 0.28 deg | 0.94 | +0.05 mm | 1.47 ms |
| CNN, soft-argmax head | **27k** | `easy` | 100% | 0.48 mm | 1.04 | 0.16 deg | 0.51 | -0.01 mm | – |
| CNN, soft-argmax head | **27k** | `hard` | 100% | **0.59 mm** | **1.32** | 0.21 deg | **0.66** | -0.02 mm | 0.36 ms |
| same, ONNX Runtime, 1 thread | 27k | `hard` | 100% | 0.59 mm | 1.32 | 0.21 deg | 0.66 | -0.02 mm | **0.22 ms** |
| same, ONNX Runtime, 8 threads | 27k | `hard` | 100% | 0.59 mm | 1.32 | 0.21 deg | 0.66 | -0.02 mm | **0.13 ms** |

The detection and accuracy cells of every row are checked against `runs/*/metrics.json` by `test_readme.py`.

**Correction, 2026-12-28.** The `easy` soft-argmax latency said 0.65 ms, the `hard` row's number; its own run file
(retrained 2026-09-06) says 0.93 ms. Both rows are the same network with the same input size, so the difference is timing
noise between runs, not a slower model. No conclusion uses this cell.

**Correction, 2027-01-01.** The latency column now comes from one session on a quiet laptop (`scripts/bench_latency.py`,
`runs/latency.json`; the median of 9 blocks of 300 calls, `hard` images only, so the `easy` cells are empty). A second run
(`runs/latency_run2.json`) agrees within 3% on six rows and within 13% on the 8-thread ONNX row. The older cells came from
separate runs: 1.70 and 0.65 ms for the two heads, 0.23 and 0.12 ms for ONNX Runtime, 0.06 ms for the calibrated baseline.
The PyTorch cells moved most. They were 200 calls timed once at the end of `train.py`, also on 8 threads and with
PyTorch 2.14.0 (pinned since the first commit), so neither explains the change. For the soft-argmax network that loop gave
0.65 and 0.93 ms after its two training runs on 8 threads and 0.42 to 1.45 ms after the four on 4 threads: it does not
repeat. Why it is slower there was not measured.

What changes: this page said that the runtime mattered more than the model (2.8x against 2.6x). That compared PyTorch on
8 threads with ONNX Runtime on one. On equal thread counts it depends on the count (`runs/latency_1thread.json`, same script
with one PyTorch thread, same day):

| | flatten head, PyTorch | soft-argmax, PyTorch | soft-argmax, ONNX Runtime | the head saves | the runtime saves |
|---|---|---|---|---|---|
| 8 threads | 1.47 ms | 0.36 ms | 0.13 ms | 4.1x | 2.8x |
| 1 thread | 0.58 ms | 0.47 ms | 0.22 ms | 1.2x | 2.1x |

The flatten head is 2.5x slower on 8 threads than on one. Why was not measured. The one-thread run was taken once, on battery,
the 8-thread run on mains power; the five rows that do not depend on the PyTorch thread count agree within 3% between the two.

Training: 12000 images, 40 epochs, AdamW 2e-3 cosine, batch 64, no augmentation,
8 CPU threads, ~4 minutes per run.

Retrain (each writes `runs/<regime>_<head>/`, with `_s<seed>` added for seeds other than 0; `train.py`'s defaults are not these runs':
20 epochs, flatten head):

```bash
python train.py --regime hard --head flat --epochs 40 --bs 64 --lr 0.002 --seed 0
python train.py --regime hard --head softargmax --epochs 40 --bs 64 --lr 0.002 --seed 0
python train.py --regime easy --head softargmax --epochs 40 --bs 64 --lr 0.002 --seed 0
```



## Training seeds

Added 2026-12-24. The rows above are one trained network each. The soft-argmax network on `hard` was trained four more
times, seeds 1 to 4, with the same command and data. Seeds, comparison and rule were written down before the runs
([SEEDS_PLAN.md](SEEDS_PLAN.md)).

| training seed | median xy | lead over OpenCV, 95 % interval | closer on | p95 xy | median yaw | p95 yaw |
|---|---|---|---|---|---|---|
| 0 (published) | 0.59 mm | 0.18 mm, 0.15 to 0.20 | 63% of images | 1.32 | 0.21 deg | 0.66 |
| 1 | 0.57 mm | 0.19 mm, 0.16 to 0.22 | 64% of images | 1.32 | 0.19 deg | 0.57 |
| 2 | 0.51 mm | 0.25 mm, 0.22 to 0.27 | 70% of images | 1.14 | 0.18 deg | 0.53 |
| 3 | 0.58 mm | 0.18 mm, 0.16 to 0.21 | 63% of images | 1.30 | 0.21 deg | 0.66 |
| 4 | 0.68 mm | 0.08 mm, 0.05 to 0.11 | 54% of images | 1.51 | 0.20 deg | 0.63 |
| calibrated OpenCV | 0.76 mm | | | 1.52 | 0.19 deg | 1.66 |

The interval resamples the 2,000 val images 10,000 times, the same images for both methods.

- **The position lead stays.** All five intervals are above 0. The mean of the five medians is 0.586 mm, 95 % t interval
  0.51 to 0.66 mm, below the baseline's 0.763 mm: a mean lead of 1.3x. The four new seeds alone give
  0.586 mm.
- **Its size depends on the seed:** from 1.1x (seed 4) to 1.5x (seed 2). The published seed is close to the mean.
- **p95 yaw is better with every seed**, by 2.5x or more. p95 position is lower with every seed too, but seed 4 only by
  0.01 mm, which is no difference in practice.
- **Median yaw has no winner:** the CNN is lower than OpenCV with 2 of 5 seeds. The published network is one of the others.
- All five soft-argmax medians are below the flatten head's 0.75 mm, but the flatten head still has one seed.
- Seeds 1 to 4 ran on 4 threads and seed 0 on 8; about 26 minutes of training together.

```bash
python scripts/train_seeds.py --budget-min 60   # skips seeds that have a run folder
python scripts/seed_spread.py                   # writes runs/seed_spread.json
```

## What the numbers actually say

**1. A wrong prior fails silently, and its own metric hides it.** "The cube is red"
misses 89% of `hard` while its accuracy on the surviving 11% looks unchanged.
Detection rate and accuracy must always be reported together or the failure is
invisible.

**2. Robustness to appearance randomisation was free, and classical.** Swapping to
"most saturated thing on a near-grey table" gives 100% detection on `hard` with about
the same error as `easy` (3.19 against 3.30 mm). So domain randomisation robustness is **not** what justified
the CNN here. Picking a better hand-written feature was cheaper and it worked.

**3. Most of the CNN's apparent win was calibration, not perception.** The v1 baseline
was dominated by a *systematic* +3.08 mm radial bias — an overhead camera sees the
cube's outward-facing side walls, so the silhouette centroid sits outside the true
projected centre. Fitting one scalar on the train split (`k = 0.952`, a -4.8% radial
correction) leaves +0.15 mm of it and takes the baseline from 3.19 mm to
**0.76 mm**. That is 93% of the gap to the CNN, closed by a single number and no
network. **Against the uncalibrated baseline the CNN looks 5.4x better; against the
calibrated one it is 1.3x better.**

**4. What the CNN clearly wins is the yaw tail.** After calibration the baseline's
*median* yaw error (0.19 deg) is actually slightly better than the CNN's (0.21 deg) —
`minAreaRect` is near-exact when the mask is clean. But its p95 is 1.66 deg against
the CNN's 0.66 deg, and p95 position is 1.52 mm against 1.32 mm. The position tails
are close; the yaw tail is 2.5x apart. For anything that feeds a
controller, the tail is the number that matters, not the median.

**5. The architectural prior beat the parameter count.** The generic flatten head
(130k params, 1.47 ms) reaches 0.75 mm. The spatial soft-argmax head (27k params,
0.36 ms) reaches 0.59 mm with a better tail — **5x smaller, more accurate, and faster**
(4.1x in PyTorch on 8 threads, 1.2x on one). The flatten head only ties the calibrated baseline (0.76 mm) and has a worse
p95, 2.00 against 1.52 mm; only its p95 yaw is
better (0.94 against 1.66 deg). Soft-argmax computes the expected pixel coordinate of each feature
channel, so a coordinate is handed to the network instead of being learned from a
flattened grid. This is the keypoint front-end used by visuomotor policies, and this
is the measurement of why.

**6. The classical method is still 8.2x faster.** 0.044 ms against 0.360 ms per image.
If 0.8 mm is inside tolerance, the CNN is the wrong engineering choice regardless of
being 1.3x more accurate.

**7. ONNX Runtime halves the time or better.** Identical weights, identical outputs
(max abs diff `6.6e-7`, task metrics unchanged to two decimals): PyTorch eager needs
0.36 ms on 8 threads, ONNX Runtime needs **0.22 ms on one thread** and 0.13 ms on
eight. On equal terms that is 2.8x at eight threads and 2.1x at one, where PyTorch needs
0.47 ms. Nothing about the network changed — only the execution engine. Before
optimising an architecture for edge latency, check whether the framework is the cost: here
it was 65% of the time on eight threads and 53% on one.

With that, the classical method's speed advantage shrinks from 8.2x to 5.0x
(0.044 ms vs 0.219 ms, both single-threaded), and a 119 KB ONNX file at 0.22 ms is a
real deployment target for a C++ ROS 2 node.



## Measured environment

Intel Core Ultra 5 225H, 14 cores, no GPU, WSL2, software OpenGL (llvmpipe).
Training speed of the one run whose log was kept (`easy`, soft-argmax, 2026-09-06, 8 threads,
`runs/training_speed.json`): 1,686 img/s in epoch 1, 2,368 at best (epoch 10), 1,682 on average over the last ten
epochs, 29% below the best. The 40 epochs add up to 4.1 minutes. WSL exposes no temperature sensor, so the cause of the
slowdown is not known. `train.py` prints the throughput of every epoch and flags one that is >20% slower than epoch 1;
in this run no epoch was (the slowest: 14%).

**Correction, 2026-12-28.** This section gave ~1750 img/s falling to ~1300 with the CPU's power limit as the cause, and
900-1080 img/s for rendering. No log of those runs was kept and the cause was never measured, so they are removed.

## Environment gotcha

`torch.onnx.export` on torch 2.14 defaults to the dynamo exporter, which imports
`onnxscript` and fails if it is absent. Passing `dynamo=False` uses the TorchScript
exporter and needs no extra dependency. Worth knowing before adding a package to a
locked-down machine for no reason.

