"""scripts/bench_latency.py without data or models: the summary, the busy-machine guard and the block order.

Run:  python test_latency.py
"""
import os
import sys
import tempfile
import types
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import bench_latency as B

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


s = B.summarise([0.20, 0.21, 0.19, 0.95, 0.20])            # one block hit by another process
check("median ignores one slow block", s == {"ms": 0.2, "min_ms": 0.19, "max_ms": 0.95, "blocks": 5}, str(s))
check("quiet below the limit only", B.is_quiet(0.99) and not B.is_quiet(1.0) and not B.is_quiet(12.7))
check("not quiet when other processes used the CPU during the run", B.is_quiet(0.4, 0.49) and not B.is_quiet(0.4, 0.5) and not B.is_quiet(1.0, 0.0))

# a fake clock that advances 1 ms per call of row a and 3 ms per call of row b, and records the order of the blocks
t, order = [0.0], []
calls = {"a": lambda: t.__setitem__(0, t[0] + 1e-3), "b": lambda: t.__setitem__(0, t[0] + 3e-3)}
real = B.summarise
B.summarise = lambda v: (order.append(len(v)), real(v))[1]
m = B.measure(calls, blocks=4, n=10, warmup=2, clock=lambda: t[0])
B.summarise = real
check("time per call, per row", abs(m["a"]["ms"] - 1.0) < 1e-6 and abs(m["b"]["ms"] - 3.0) < 1e-6, str(m))
check("every row gets every block", order == [4, 4] and m["a"]["blocks"] == 4)

seq = []
B.measure({"a": lambda: seq.append("a"), "b": lambda: seq.append("b")}, blocks=2, n=1, warmup=0)
check("rows take turns block by block", seq == ["a", "b", "a", "b"], str(seq))

# 60 s run, 8 own threads: 400 s of CPU are ours, 6 s belong to other processes
check("own threads are not counted as other processes", abs(B.others_cores(406.0, 400.0, 60.0) - 0.1) < 1e-9 and B.others_cores(5.0, 5.2, 1.0) == 0.0)
clocks = {"busy": 1000.0, "own": 50.0, "wall": 7.0}            # the same run through the function that main calls


def work():
    for k, dt in (("busy", 406.0), ("own", 400.0), ("wall", 60.0)):
        clocks[k] += dt
    return "result"


res, others = B.with_others(work, *(lambda k=k: clocks[k] for k in ("busy", "own", "wall")))
check("a run reports only the CPU of other processes", res == "result" and abs(others - 0.1) < 1e-9, f"{res}, {others}")

# conditions() only reads the version of these libraries, so stand-ins are enough and the test needs none of them
with mock.patch.dict(sys.modules, {m: types.SimpleNamespace(__version__="0") for m in ("cv2", "onnxruntime", "torch")}):
    quiet = [B.conditions(*c)["quiet"] for c in ((0.4, 5.0, 0.1), (0.4, 5.0, 0.5), (1.0, 5.0, 0.1))]
check("the run file says quiet only when load and other processes are low", quiet == [True, False, False], str(quiet))

with tempfile.NamedTemporaryFile("w", suffix="stat") as f:
    hz = os.sysconf("SC_CLK_TCK")
    f.write(f"cpu  {3 * hz} {hz} {2 * hz} {900 * hz} {50 * hz} 0 {hz} 0 0 0\ncpu0 1 1 1 1 1 1 1 1 0 0\n")
    f.flush()
    check("idle and iowait are not busy", B.busy_seconds(f.name) == 7.0, str(B.busy_seconds(f.name)))

check("refuses on a busy machine", "not below 1.0" in (B.refusal(12.7, False) or ""))
check("starts when quiet, or when asked to", B.refusal(0.4, False) is None and B.refusal(12.7, True) is None)

print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
