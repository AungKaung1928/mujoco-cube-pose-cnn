"""Latency of every method in the README table, measured in ONE session, with the conditions written down.

The table's latency cells came from separate runs on different days, some on a busy machine. This script
times all rows back to back (blocks of the rows take turns, so slow drift hits every row alike) and stores
the load average, the CPU use of other processes, CPU model, usable CPUs and library versions next to the numbers.

    python scripts/bench_latency.py                # refuses when the 1-minute load average is 1.0 or more
    python scripts/bench_latency.py --allow-busy   # runs anyway; the file then says "quiet": false

Writes runs/latency.json. Per row: the median over blocks of the mean time per call (batch 1), and the spread.
Needs data/hard (val split) and runs/hard_{flat,softargmax}/final.pt + model.onnx.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
QUIET_LOAD = 1.0        # 1-minute load average before the run
QUIET_OTHERS = 0.5      # CPU cores that other processes use during the run


def summarise(block_ms):
    """Per-block mean times (ms) -> median, min and max. The median ignores a block hit by another process."""
    b = np.asarray(block_ms, float)
    return {"ms": round(float(np.median(b)), 4), "min_ms": round(float(b.min()), 4), "max_ms": round(float(b.max()), 4),
            "blocks": int(b.size)}


def is_quiet(load1, others=0.0):
    """load1: 1-minute load average before the run. others: cores that other processes used during it."""
    return bool(load1 < QUIET_LOAD and others < QUIET_OTHERS)


def refusal(load1, allow_busy):
    """The message to stop with, or None when the run may start."""
    if is_quiet(load1) or allow_busy:
        return None
    return (f"load average {load1:.2f} is not below {QUIET_LOAD}: the machine is busy, latency would be wrong. "
            "Close other jobs, or pass --allow-busy to record a run that is marked as not quiet.")


def cpu_model(path="/proc/cpuinfo"):
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def busy_seconds(path="/proc/stat"):
    """CPU time of all processes since boot, idle and iowait left out."""
    with open(path) as f:
        user, nice, system, _idle, _iowait, irq, softirq, steal = map(int, f.readline().split()[1:9])
    return (user + nice + system + irq + softirq + steal) / os.sysconf("SC_CLK_TCK")


def others_cores(busy_s, own_s, wall_s):
    """Average number of cores in use by other processes. The load average cannot tell them from our own threads."""
    return max(0.0, (busy_s - own_s) / wall_s)


def with_others(work, busy=busy_seconds, own=time.process_time, wall=time.perf_counter):
    """Run work(). Returns its result and the cores that other processes used meanwhile."""
    b, o, w = busy(), own(), wall()
    res = work()
    return res, others_cores(busy() - b, own() - o, wall() - w)


def conditions(load_before, load_after, others):
    import cv2
    import onnxruntime
    import torch
    return {"load1_before": round(load_before, 2), "load1_after": round(load_after, 2),
            "other_processes_cores": round(others, 2), "quiet": is_quiet(load_before, others),
            "quiet_means": f"1-minute load average below {QUIET_LOAD} before the run, other processes below {QUIET_OTHERS} cores during it. "
                           "Under WSL the CPU use of Windows programs is not visible here",
            "cpu": cpu_model(), "cpus_usable": len(os.sched_getaffinity(0)), "python": platform.python_version(),
            "torch": torch.__version__, "onnxruntime": onnxruntime.__version__, "opencv": cv2.__version__,
            "date": time.strftime("%Y-%m-%d")}


def rows(threads):
    """{row name: zero-argument call that handles one image}."""
    import onnxruntime as ort
    import torch

    import common as C
    from baseline_cv import predict
    from model import PoseNet
    from train import to_batch

    imgs, _, meta = C.load_split(ROOT, "hard", "val")
    size = meta["img_size"]
    frames = [np.ascontiguousarray(imgs[i]) for i in range(64)]      # the classical cost depends on the image, so cycle a few
    state = {"i": 0}

    def classical(method, k=None):
        def call():
            state["i"] = (state["i"] + 1) % len(frames)
            p = predict(frames[state["i"]], method, size)
            if p is not None and k is not None:
                p = (p[0] * k, p[1] * k, p[2])
        return call

    x, _ = to_batch(imgs, np.array([0]))
    torch.set_num_threads(threads)

    def cnn(head):
        net = PoseNet(head)
        net.load_state_dict(torch.load(os.path.join(ROOT, "runs", f"hard_{head}", "final.pt"), map_location="cpu"))
        net.eval()

        def call():
            with torch.no_grad():
                net(x)
        return call

    def onnx(th):
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = th, 1
        s = ort.InferenceSession(os.path.join(ROOT, "runs", "hard_softargmax", "model.onnx"), so, providers=["CPUExecutionProvider"])
        feed = {"image": x.numpy()}
        return lambda: s.run(None, feed)

    return {"opencv_red": classical("red"), "opencv_sat": classical("sat"), "opencv_v2": classical("sat", k=0.95),   # v2 = sat + one multiply; the value of k does not change the cost
            "cnn_flat_torch": cnn("flat"), "cnn_softargmax_torch": cnn("softargmax"),
            "cnn_softargmax_onnx_1t": onnx(1), "cnn_softargmax_onnx_8t": onnx(8)}


def measure(calls, blocks, n, warmup=20, clock=time.perf_counter):
    """Round-robin: block 1 of every row, then block 2 of every row, ..."""
    for call in calls.values():
        for _ in range(warmup):
            call()
    out = {k: [] for k in calls}
    for _ in range(blocks):
        for k, call in calls.items():
            t0 = clock()
            for _ in range(n):
                call()
            out[k].append((clock() - t0) / n * 1e3)
    return {k: summarise(v) for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=9)
    ap.add_argument("--n", type=int, default=300, help="calls per block")
    ap.add_argument("--threads", type=int, default=8, help="PyTorch threads (the table row says 8)")
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "latency.json"))
    a = ap.parse_args()
    before = os.getloadavg()[0]
    if refusal(before, a.allow_busy):
        sys.exit(refusal(before, a.allow_busy))
    calls = rows(a.threads)
    res, others = with_others(lambda: measure(calls, a.blocks, a.n))
    out = {"conditions": {**conditions(before, os.getloadavg()[0], others), "torch_threads": a.threads, "calls_per_block": a.n},
           "batch": 1, "rows": res}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))
