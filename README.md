# mujoco-cube-pose-cnn

[![ci](https://github.com/AungKaung1928/mujoco-cube-pose-cnn/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/mujoco-cube-pose-cnn/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)](.github/workflows/ci.yml)

Estimates the planar pose `(x, y, yaw)` of a cube from one 128x128 MuJoCo render: a 27k-parameter CNN with a soft-argmax head reaches 0.59 mm median error (mean of five training seeds, 0.51 to 0.68) against 0.76 mm for a calibrated OpenCV baseline (a 1.3x lead), in about 0.2 ms on one thread through ONNX Runtime.

<img src="docs/media/predictions.png" width="720" alt="First 8 hard val images, white outline ground-truth top face, black outline predicted, per-image error above each">

The tracked ONNX model on the first 8 `hard` val images, not selected: white = ground truth, black = prediction (`scripts/make_demo.py`, needs `data/`).

All numbers: `hard` regime (random hue, light, table shade), `val` split, n=2000, one training seed (0) per CNN row, median xy error unless stated. The soft-argmax CNN was trained with four more seeds, see [Training seeds](#training-seeds).

```mermaid
flowchart LR
    R["MuJoCo render<br/>128x128 RGB, overhead camera<br/>1 px = 2.72 mm<br/>12k train / 2k val"]
    B1["Baseline 1: OpenCV threshold<br/>red hue: detect 10.9%, 3.22 mm<br/>saturation: detect 100%, 3.19 mm<br/>radial bias +3.08 mm, 0.04–0.05 ms"]
    B2["Baseline 2: + 1 scalar fit on train<br/>k = 0.952, radial bias +0.15 mm<br/>0.76 mm median, p95 1.52 mm<br/>0.04 ms"]
    C1["CNN flatten head, 130k params<br/>0.75 mm median, p95 2.00 mm<br/>1.47 ms PyTorch, 8 threads"]
    C2["CNN soft-argmax head, 27k params<br/>0.59 mm median, p95 1.32 mm<br/>0.36 ms PyTorch, 8 threads"]
    O["ONNX Runtime, same weights<br/>0.59 mm, max abs diff 6.6e-7<br/>0.22 ms on 1 thread, 0.13 ms on 8"]
    R --> B1
    B1 -->|"fix the -4.8% radial bias: 3.19 to 0.76 mm, 93% of the gap"| B2
    B2 -->|"the rest of the gap: 0.76 to 0.59 mm"| C2
    B2 -.-> C1
    C2 --> O
```

### Results

| method | params | regime | detect | median xy | p95 xy | median yaw | p95 yaw | latency |
|---|---|---|---|---|---|---|---|---|
| OpenCV, fixed red hue | 0 | `hard` | **10.9%** | 3.22 mm | 5.21 | 0.19 deg | 1.24 | 0.05 ms |
| OpenCV, saturation | 0 | `hard` | 100% | 3.19 mm | 4.24 | 0.19 deg | 1.66 | 0.04 ms |
| **v2** OpenCV + 1 calibrated scalar | 1 | `hard` | 100% | 0.76 mm | 1.52 | 0.19 deg | 1.66 | 0.04 ms |
| CNN, flatten head | 130k | `hard` | 100% | 0.75 mm | 2.00 | 0.28 deg | 0.94 | 1.47 ms |
| CNN, soft-argmax head | **27k** | `hard` | 100% | **0.59 mm** | **1.32** | 0.21 deg | **0.66** | 0.36 ms |
| same, ONNX Runtime, 1 thread | 27k | `hard` | 100% | 0.59 mm | 1.32 | 0.21 deg | 0.66 | **0.22 ms** |
| same, ONNX Runtime, 8 threads | 27k | `hard` | 100% | 0.59 mm | 1.32 | 0.21 deg | 0.66 | **0.13 ms** |

The calibrated baseline is close: the soft-argmax CNN leads it by 1.3x in median position (0.59 against 0.76 mm), 1.52 to 1.32 mm at p95, and more clearly in p95 yaw. The flatten-head CNN only ties it on the median (0.75 mm) and is worse at p95.

### Training seeds

| training seed | median xy | lead over OpenCV, 95 % interval | closer on | p95 xy | median yaw | p95 yaw |
|---|---|---|---|---|---|---|
| 0 (published) | 0.59 mm | 0.18 mm, 0.15 to 0.20 | 63% of images | 1.32 | 0.21 deg | 0.66 |
| 1 | 0.57 mm | 0.19 mm, 0.16 to 0.22 | 64% of images | 1.32 | 0.19 deg | 0.57 |
| 2 | 0.51 mm | 0.25 mm, 0.22 to 0.27 | 70% of images | 1.14 | 0.18 deg | 0.53 |
| 3 | 0.58 mm | 0.18 mm, 0.16 to 0.21 | 63% of images | 1.30 | 0.21 deg | 0.66 |
| 4 | 0.68 mm | 0.08 mm, 0.05 to 0.11 | 54% of images | 1.51 | 0.20 deg | 0.63 |
| calibrated OpenCV | 0.76 mm | | | 1.52 | 0.19 deg | 1.66 |

Added 2026-12-24: the CNN is ahead with all five training seeds, by 0.08 to 0.25 mm on the same 2,000 images. The size of the lead depends on the seed; the average median error is 0.59 mm (95 % interval over seeds 0.51 to 0.66). At p95 position seed 4 is level with OpenCV (1.51 against 1.52 mm). The rule was fixed before the new runs: [docs/SEEDS_PLAN.md](docs/SEEDS_PLAN.md).

**Correction, 2026-12-23.** The OpenCV rows were 3.48, 3.41 and 1.91 mm until this date. `baseline_cv.py` mixed two pixel conventions and lost half a pixel (1.36 mm) in each image axis, which made the CNN look 3.3x better instead of 1.3x. The CNN numbers did not change. Details: [docs/RESULTS.md](docs/RESULTS.md).

**Latency, measured again 2027-01-01.** `scripts/bench_latency.py` timed all rows in one session on a quiet laptop (`runs/latency.json`: median of 9 blocks of 300 calls, batch 1, PyTorch on 8 threads). A second run right after it (`runs/latency_run2.json`) agrees within 3% on six rows and within 13% on the 8-thread ONNX row. With PyTorch on one thread (`runs/latency_1thread.json`, one run, on battery) the flatten head needs 0.58 ms and the soft-argmax head 0.47 ms: the flatten head is slower on 8 threads than on one. The PyTorch cells said 1.70 and 0.65 ms before: 200 calls, timed once at the end of each training run. That loop does not repeat: for the soft-argmax network it gave 0.65 and 0.93 ms after its two training runs on 8 threads and 0.42 to 1.45 ms after the four on 4 threads, all with the PyTorch version used here. Other short loops also moved: one-thread ONNX 0.27 ms in the committed `runs/hard_softargmax/onnx_report.json` and 0.19 to 0.23 ms on 2026-11-21, so read it as about 0.2 ms; the classical rows 0.13 to 0.19 ms in the committed `runs/baseline_*/metrics.json`, regenerated on 2026-12-23 on a busy machine. The accuracy columns are exact across runs.

The `easy` regime, the radial-bias column, INT8 results and how each was found: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Linux, Python 3.10+, CPU only.

```bash
git clone <this repo URL>
cd mujoco-cube-pose-cnn
python3 -m venv .venv && . .venv/bin/activate        # first time only
pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple -r requirements.txt   # first time only
./verify.sh
# tier 1: yaw fold, projection, metric, head parameter counts, all "ok", under 10 s.
# Without data/ it stops there and prints the two commands that render it (25-50 s on one thread, depending on machine load);
# run them and ./verify.sh again to re-score the tracked checkpoints through PyTorch and ONNX Runtime.
python test_readme.py   # the table above against runs/*/metrics.json
```

With uv, add `--index-strategy unsafe-best-match` to the install line.

`train.py`, `quantize_int8.py` and `scripts/make_demo.py` overwrite tracked files; after a trial run, `git checkout runs docs/media` restores them (it drops every uncommitted change there).

## How it works

- `gen_dataset.py` renders a cube at a random pose under an overhead camera; `easy` keeps colours fixed, `hard` randomises hue, light and table shade.
- `baseline_cv.py`: threshold, contour, `minAreaRect`, then one scalar fitted on train removes the radial bias.
- `model.py`: small CNN with a flatten head or a spatial soft-argmax head; `export_onnx.py` and `quantize_int8.py` for ONNX Runtime fp32 and INT8.

## License

MIT, see LICENSE.
