# Plan: does "the CNN beats the classical method" hold for more training seeds?

Written 2026-12-24, before any of the new runs. The result of seed 0 was already known.

**Outcome, added the same day after the runs: the claim stays** ([RESULTS.md](RESULTS.md#training-seeds)). Nothing below was changed.

**Claim under test** (README): the soft-argmax CNN has a lower median position error than the calibrated OpenCV
baseline, 0.59 against 0.76 mm, 1.3x. It rests on one trained network. The baseline has no training seed: it is one
scalar fitted on the train split, so its number is fixed for this data.

## Runs

- Training seeds **1, 2, 3 and 4**, in this order, soft-argmax head, `hard` regime. Together with the published seed 0
  that makes five. No other seed is added and none is dropped.
- The command of the published row, only `--seed` differs: `train.py --regime hard --head softargmax --epochs 40
  --bs 64 --lr 0.002 --seed S`. Same `data/`, same final-epoch rule, same package versions as `requirements.txt`.
- One difference: 4 CPU threads instead of 8. That changes rounding, not the method.
- The published checkpoint, the ONNX files and the INT8 numbers stay those of seed 0.

## Comparison

`scripts/seed_spread.py` scores all five networks and the baseline on the same 2,000 `hard` val images.

- **Per seed, paired:** baseline median error minus CNN median error, with a 95 % interval from 10,000 bootstrap
  samples of the images; both methods get the same images in each sample. A seed is a **win** if the whole interval
  is above 0. Also reported: the share of images on which the CNN is closer.
- **Over seeds:** mean of the five CNN medians, with a 95 % t interval (4 degrees of freedom), against the baseline's
  median of 0.763 mm.

## Rule

First line that applies:

| Condition | The claim |
|---|---|
| the mean over seeds is not below the baseline, or 3 or more of the 5 seeds are not wins | **goes**: no position lead is claimed |
| all 5 seeds are wins, and the t interval ends below the baseline | **stays**, with the mean ratio over seeds instead of 1.3x |
| anything else | **weakens**: "lower on average, not with every training seed" |

The README also says that the CNN is better at p95 position (1.32 against 1.52 mm) and p95 yaw (0.66 against
1.66 deg). Each of these stays only if all five seeds are below the baseline; otherwise it is reported per seed.

Whatever the outcome, every seed goes into the table, and the mean over seeds is the number in the first paragraph.
The mean of the four new seeds alone is given too, because seed 0 was published before this plan.

If time runs out, the finished seeds are reported as an unfinished test and the claim is not upgraded: with fewer than
five seeds it can weaken or go, not stay.

## Time

Measured 2026-12-24 with two other jobs on the laptop, 2 threads, 190 batches: 526 img/s, so 480,000 images and 40 val
passes take about 16 minutes per seed. **Estimate:** about 65 minutes for four seeds, less if 4 threads are faster.
Limit: 90 minutes of computing. `scripts/train_seeds.py` skips finished seeds and starts none that would not fit.
A seed that is stopped in the middle starts again from the beginning; `train.py` has no mid-run checkpoint.

## What it cannot show

- Only the soft-argmax head is repeated. The flatten head (0.75 mm) and the `easy` row (0.48 mm) keep one seed.
- The val split was already used to compare the two heads, so it is not an untouched test set.
- One renderer, one cube, one camera; the train and val images come from the same generator. No real images.
