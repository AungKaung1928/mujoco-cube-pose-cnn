"""README / docs/RESULTS.md results table (CNN and classical rows) against runs/*/metrics.json (stdlib only).

Run:  python test_readme.py
"""
import json
import os
import re

import common as C
HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


# README.md is the short page; the full write-up it links lives in docs/RESULTS.md.
LINES = []
for doc in ("README.md", os.path.join("docs", "RESULTS.md")):
    with open(os.path.join(HERE, doc), encoding="utf-8") as f:
        LINES += f.read().splitlines()

# every latency cell comes from one session of scripts/bench_latency.py
with open(os.path.join(HERE, "runs", "latency.json")) as f:
    LAT = json.load(f)
with open(os.path.join(HERE, "runs", "latency_1thread.json")) as f:
    LAT1 = json.load(f)
MS, MS1 = ({k: r["ms"] for k, r in x["rows"].items()} for x in (LAT, LAT1))
for label, run, row in (("CNN, flatten head", "hard_flat", "cnn_flat_torch"), ("CNN, soft-argmax head", "hard_softargmax", "cnn_softargmax_torch")):
    with open(os.path.join(HERE, "runs", run, "metrics.json")) as f:
        m = json.load(f)
    line = next(l for l in LINES if l.startswith(f"| {label} |"))
    got = [c.strip().strip("*") for c in line.strip().strip("|").split("|")][4:9]
    want = [f"{m['xy_median_mm']:.2f} mm", f"{m['xy_p95_mm']:.2f}", f"{m['yaw_median_deg']:.2f} deg",
            f"{m['yaw_p95_deg']:.2f}", f"{MS[row]:.2f} ms"]
    check(label, got == want, f"README {got} vs JSON {want}")

# Classical rows, from `baseline_cv.py --regime hard --method red|sat --out runs/baseline_<m>/metrics.json`
# and `baseline_v2.py --regime hard --method sat --out runs/baseline_v2/metrics.json`:
# accuracy and detection rate only; their latency cells are tied to runs/latency.json below.
for label, run in (("OpenCV, fixed red hue", "baseline_red"), ("OpenCV, saturation", "baseline_sat"),
                   ("**v2** OpenCV + 1 calibrated scalar", "baseline_v2")):
    with open(os.path.join(HERE, "runs", run, "metrics.json")) as f:
        m = json.load(f)
    line = next(l for l in LINES if l.startswith(f"| {label} |"))
    got = [c.strip().strip("*") for c in line.strip().strip("|").split("|")][3:8]
    tenths = (2000 * m["detected"] + m["n"]) // (2 * m["n"])   # percent x 10, half rounds up: 217/2000 = 10.85
    want = ["100%" if m["detected"] == m["n"] else f"{tenths // 10}.{tenths % 10}%",
            f"{m['xy_median_mm']:.2f} mm", f"{m['xy_p95_mm']:.2f}", f"{m['yaw_median_deg']:.2f} deg",
            f"{m['yaw_p95_deg']:.2f}"]
    check(label, got == want, f"README {got} vs JSON {want}")

# The pipeline diagram at the top repeats the headline numbers; its latency is checked with the tables below.
def load(run, name="metrics.json"):
    with open(os.path.join(HERE, "runs", run, name)) as f:
        return json.load(f)


red, sat, v2 = load("baseline_red"), load("baseline_sat"), load("baseline_v2")
flat, soft = load("hard_flat"), load("hard_softargmax")
onnx = load("hard_softargmax", "onnx_report.json")
tenths = (2000 * red["detected"] + red["n"]) // (2 * red["n"])
gap = (sat["xy_median_mm"] - v2["xy_median_mm"]) / (sat["xy_median_mm"] - soft["xy_median_mm"])
diagram = [
    f"red hue: detect {tenths // 10}.{tenths % 10}%, {red['xy_median_mm']:.2f} mm",
    f"saturation: detect 100%, {sat['xy_median_mm']:.2f} mm" if sat["detected"] == sat["n"] else "?",
    f"radial bias {sat['radial_bias_mm']:+.2f} mm",
    f"k = {v2['radial_scale_k']:.3f}, radial bias {v2['radial_bias_mm']:+.2f} mm",
    f"{v2['xy_median_mm']:.2f} mm median, p95 {v2['xy_p95_mm']:.2f} mm",
    f"{flat['params'] // 1000}k params<br/>{flat['xy_median_mm']:.2f} mm median, p95 {flat['xy_p95_mm']:.2f} mm<br/>{MS['cnn_flat_torch']:.2f} ms PyTorch",
    f"{soft['params'] // 1000}k params<br/>{soft['xy_median_mm']:.2f} mm median, p95 {soft['xy_p95_mm']:.2f} mm<br/>{MS['cnn_softargmax_torch']:.2f} ms PyTorch",
    f"{soft['xy_median_mm']:.2f} mm, max abs diff {onnx['max_abs_diff']:.1e}".replace("e-0", "e-"),
    f"fix the {100 * (v2['radial_scale_k'] - 1):.1f}% radial bias: {sat['xy_median_mm']:.2f} to "
    f"{v2['xy_median_mm']:.2f} mm, {100 * gap:.0f}% of the gap",
]
text = "\n".join(LINES)
# README only: docs/RESULTS.md repeats the scale, so the joined text would hide a README edit
with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
    check("diagram pixel scale", f"128x128 RGB, overhead camera<br/>1 px = {1000 / C.px_per_m(128):.2f} mm" in f.read())
check("pipeline diagram", all(d in text for d in diagram),
      f"missing: {[d for d in diagram if d not in text]}")

# Opening sentence repeats the headline; ONNX rows repeat the accuracy of the exported graph.
spread = load("", "seed_spread.json")
meds = [r["xy_median_mm"] for r in spread["rows"]]
check("opening sentence", f"a {soft['params'] // 1000}k-parameter CNN with a soft-argmax head reaches "
      f"{sum(meds) / 5:.2f} mm median error (mean of five training seeds, {min(meds):.2f} to {max(meds):.2f}) against "
      f"{v2['xy_median_mm']:.2f} mm for a calibrated OpenCV baseline (a {v2['xy_median_mm'] / (sum(meds) / 5):.1f}x lead)" in next(l for l in LINES if l.startswith("Estimates the planar pose")))
for label, line in ((x, l) for x in ("same, ONNX Runtime, 1 thread", "same, ONNX Runtime, 8 threads")
                    for l in LINES if l.startswith(f"| {x} |")):   # README and RESULTS copies
    got = [c.strip().strip("*") for c in line.strip().strip("|").split("|")][1:8]
    o = onnx["onnx"]
    want = [f"{soft['params'] // 1000}k", "`hard`", "100%", f"{o['xy_median_mm']:.2f} mm", f"{o['xy_p95_mm']:.2f}",
            f"{o['yaw_median_deg']:.2f} deg", f"{o['yaw_p95_deg']:.2f}"]
    check(label, got == want, f"README {got} vs JSON {want}")
# the note under the table quotes the committed file's 1-thread latency; that copy is tied
check("ONNX note: committed 1-thread latency",
      f"{onnx['latency_ms']['1']:.2f} ms in the committed `runs/hard_softargmax/onnx_report.json`" in "\n".join(LINES))
for label, m in (("CNN, flatten head", flat), ("CNN, soft-argmax head", soft)):
    line = next(l for l in LINES if l.startswith(f"| {label} |"))
    check(f"{label}: params", line.split("|")[2].strip().strip("*") == f"{m['params'] // 1000}k")

q0, qs, qk = (load("hard_softargmax", f"int8_report{t}.json") for t in ("", "_fp32softargmax", "_fp32kp"))
int8 = [f"from {q0['fp32']['xy_median_mm']:.3f} to {q0['int8']['xy_median_mm']:.3f} mm",
        f"radial bias from {q0['fp32']['radial_bias_mm']:.2f} to {q0['int8']['radial_bias_mm']:.2f} mm",
        f"gives {qs['int8']['xy_median_mm']:.3f} mm and bias {qs['int8']['radial_bias_mm']:.2f} mm",
        f"keypoint conv, {qk['int8']['xy_median_mm']:.3f} mm",
        f"{q0['latency_ms_p50_1t']['fp32']:.3f} → {q0['latency_ms_p50_1t']['int8']:.3f} ms"]
sm8, ex8 = (load("hard_softargmax", f"int8_report{t}.json")["int8"] for t in ("_fp32smonly", "_fp32expect"))
int8 += [f"Softmax node alone in fp32 gives {sm8['xy_median_mm']:.3f} mm",
         f"(Mul, ReduceSum) {ex8['xy_median_mm']:.3f} mm and bias {ex8['radial_bias_mm']:.2f} mm"]
a16 = load("hard_softargmax", "int8_report_a16w8.json")
int8 += [f"(`--act16`) confirm it, {a16['int8']['xy_median_mm']:.3f} mm and bias {a16['int8']['radial_bias_mm']:.2f} mm",
         f"run at {a16['latency_ms_p50_1t']['int8']:.3f} ms against fp32's {a16['latency_ms_p50_1t']['fp32']:.3f} ms"]
mech = load("hard_softargmax", "int8_mechanism.json")["rows"]
int8 += [f"logits {mech['logits']['xy_median_mm']:.3f} mm, probability map {mech['probability_map']['xy_median_mm']:.3f} mm, "
         f"both {mech['both']['xy_median_mm']:.3f} mm and bias {mech['both']['radial_bias_mm']:.2f} mm"]
f32 = q0["fp32"]["xy_median_mm"]
int8 += [f"per-channel, {q0['calib_images']} {q0['calib_split']} images; ORT {q0['ort']}, 1 thread",
         f"the rest of the INT8 network still costs about {qk['int8']['xy_median_mm'] - f32:.2f}–"
         f"{qs['int8']['xy_median_mm'] - f32:.2f} mm",
         f"{q0['bytes']['fp32'] / 1000:.0f} → {q0['bytes']['int8'] / 1000:.0f} KB"]
check("INT8 key point", all(x in text for x in int8) and q0["fp32"] == load("hard_softargmax", "onnx_report.json")["onnx"]
      and a16["activations"] == "uint16" and abs(mech["fp32"]["xy_median_mm"] - load("hard_softargmax")["xy_median_mm"]) < 1e-9 and qs["fp32_nodes"] > 0 and qk["fp32_nodes"] > qs["fp32_nodes"], f"missing: {[x for x in int8 if x not in text]}")

print("training seed note (runs/*/metrics.json args)")
seeds = {load(r)["args"]["seed"] for r in ("hard_flat", "hard_softargmax")}
check("README seed", len(seeds) == 1 and f"one training seed ({seeds.pop()}) per CNN row" in text, "README must name the one seed")

print("retrain commands (runs/*/metrics.json args)")
for r in ("hard_flat", "hard_softargmax", "easy_softargmax"):
    a = load(r)["args"]
    cmd = (f"python train.py --regime {a['regime']} --head {a['head']} --epochs {a['epochs']} "
           f"--bs {a['bs']} --lr {a['lr']:g} --seed {a['seed']}")
    check(f"retrain command {r}", a["limit"] == 0 and f"{a['regime']}_{a['head']}" == r and cmd in text, cmd)

print("docs/RESULTS.md full table, every row (the checks above match the first row per label, the README copy)")
with open(os.path.join(HERE, "docs", "RESULTS.md"), encoding="utf-8") as f:
    full = [l for l in f.read().splitlines() if l.startswith("| ") and ("`easy`" in l or "`hard`" in l)]
RUN = {("OpenCV, fixed red hue", "hard"): "baseline_red", ("OpenCV, saturation", "hard"): "baseline_sat",
       ("v2 OpenCV + 1 calibrated scalar", "hard"): "baseline_v2", ("CNN, flatten head", "hard"): "hard_flat",
       ("CNN, soft-argmax head", "hard"): "hard_softargmax", ("CNN, soft-argmax head", "easy"): "easy_softargmax",
       ("OpenCV, saturation", "easy"): "baseline_sat_easy", ("v2 OpenCV + 1 calibrated scalar", "easy"): "baseline_v2_easy"}
seen = set()
for l in full:
    c = [x.strip().replace("*", "") for x in l.strip().strip("|").split("|")]
    if len(c) != 10 or c[0].startswith("same,"):
        continue                                  # other tables; ONNX rows are checked against onnx_report.json above
    key = (c[0], c[2].strip("`"))
    seen.add(key)
    m = load(RUN[key])
    det, n = m.get("detected"), m.get("n")        # CNN runs regress a pose for every image: no detection stage
    t10 = (2000 * det + n) // (2 * n) if det is not None else 1000
    want = ["100%" if t10 == 1000 else f"{t10 // 10}.{t10 % 10}%",
            f"{m['xy_median_mm']:.2f} mm", f"{m['xy_p95_mm']:.2f}", f"{m['yaw_median_deg']:.2f} deg",
            f"{m['yaw_p95_deg']:.2f}", f"{m['radial_bias_mm']:+.2f} mm".replace("+-", "-")]
    check(f"RESULTS row {key}", c[3:9] == want, f"RESULTS {c[3:9]} vs JSON {want}")
check("RESULTS full table covers every row", seen == set(RUN), f"{seen ^ set(RUN)}")

print("docs/RESULTS.md key points (RESULTS text only; the diagram checks above can match README.md instead)")
with open(os.path.join(HERE, "docs", "RESULTS.md"), encoding="utf-8") as f:
    res = " ".join(f.read().split())
keys = [
    f'"The cube is red" detects only {tenths // 10}.{tenths % 10}% of `hard` while its error on the survivors looks unchanged ({red["xy_median_mm"]:.2f} mm)',
    f"detects 100% at {sat['xy_median_mm']:.2f} mm" if sat["detected"] == sat["n"] else "?",
    f"systematic {sat['radial_bias_mm']:+.2f} mm radial bias",
    f"one scalar `k = {v2['radial_scale_k']:.3f}` fit on the train split removes most of it and takes the baseline from "
    f"{sat['xy_median_mm']:.2f} mm to {v2['xy_median_mm']:.2f} mm — {100 * gap:.0f}% of the gap",
    f"median yaw error ({v2['yaw_median_deg']:.2f} deg) is slightly better than the CNN's ({soft['yaw_median_deg']:.2f} deg)",
    f"its p95 is {v2['yaw_p95_deg']:.2f} deg against {soft['yaw_p95_deg']:.2f} deg and p95 position is "
    f"{v2['xy_p95_mm']:.2f} mm against {soft['xy_p95_mm']:.2f} mm",
]
keys.append(f"soft-argmax head ({soft['params'] // 1000}k params, {MS['cnn_softargmax_torch']:.2f} ms) reaches {soft['xy_median_mm']:.2f} mm "
            f"with a better tail than the generic flatten head ({flat['params'] // 1000}k params, {MS['cnn_flat_torch']:.2f} ms, "
            f"{flat['xy_median_mm']:.2f} mm) — {flat['params'] / soft['params']:.0f}x smaller, "
            f"more accurate, and faster ({MS['cnn_flat_torch'] / MS['cnn_softargmax_torch']:.1f}x in PyTorch on 8 threads, "
            f"{MS1['cnn_flat_torch'] / MS1['cnn_softargmax_torch']:.1f}x on one)")
check("RESULTS key points", all(k in res for k in keys), f"missing: {[k for k in keys if k not in res]}")
keys += [f"*median* yaw error ({v2['yaw_median_deg']:.2f} deg) is actually slightly better than the CNN's ({soft['yaw_median_deg']:.2f} deg)",
         f"But its p95 is {v2['yaw_p95_deg']:.2f} deg against the CNN's {soft['yaw_p95_deg']:.2f} deg, and p95 position is "
         f"{v2['xy_p95_mm']:.2f} mm against {soft['xy_p95_mm']:.2f} mm",
         f"generic flatten head ({flat['params'] // 1000}k params, {MS['cnn_flat_torch']:.2f} ms) reaches {flat['xy_median_mm']:.2f} mm. "
         f"The spatial soft-argmax head ({soft['params'] // 1000}k params, {MS['cnn_softargmax_torch']:.2f} ms) reaches {soft['xy_median_mm']:.2f} mm",
         f"a {load('hard_softargmax', 'int8_report.json')['bytes']['fp32'] / 1000:.0f} KB ONNX file"]
check("RESULTS discussion points 4-5 and file size", all(k in res for k in keys[-4:]), f"missing: {[k for k in keys[-4:] if k not in res]}")
sa = soft["args"]
lr_txt = f"{sa['lr']:.0e}".replace("e-0", "e-")   # 2e-3, as written
body = [f"systematic* {sat['radial_bias_mm']:+.2f} mm radial bias",
        f"(`k = {v2['radial_scale_k']:.3f}`, a {100 * (v2['radial_scale_k'] - 1):.1f}% radial correction)",
        f"takes the baseline from {sat['xy_median_mm']:.2f} mm to **{v2['xy_median_mm']:.2f} mm**. That is {100 * gap:.0f}% of the gap",
        f"{sa['epochs']} epochs, AdamW {lr_txt} cosine, batch {sa['bs']}"]
check("RESULTS calibration paragraph and training line", all(b in res for b in body), f"missing: {[b for b in body if b not in res]}")
# "Training: N images": train.py ran with limit 0 (the whole split) and the split size is gen_dataset.py's --n default
with open(os.path.join(HERE, "gen_dataset.py")) as f:
    n_default = int(re.search(r'add_argument\("--n", type=int, default=(\d+)', f.read()).group(1))
check("RESULTS training image count", sa["limit"] == 0 and f"Training: {n_default} images" in res,
      f"limit {sa['limit']}, want 'Training: {n_default} images'")
check("RESULTS: v2 yaw median really is below the CNN's", v2["yaw_median_deg"] < soft["yaw_median_deg"])

# The note under the results table gives the classical latency range of the committed files.
cl = [load(r, "metrics.json")["latency_ms"] for r in ("baseline_red", "baseline_sat", "baseline_v2",
                                                          "baseline_sat_easy", "baseline_v2_easy")]
check("README classical latency range", f"{min(cl):.2f} to {max(cl):.2f} ms in the committed `runs/baseline_*/metrics.json`" in "\n".join(LINES),
      f"want {min(cl):.2f} to {max(cl):.2f} ms")

check("diagram arrow: rest of the gap", f'"the rest of the gap: {v2["xy_median_mm"]:.2f} to {soft["xy_median_mm"]:.2f} mm"' in "\n".join(LINES))

# docs/RESULTS.md correction paragraph: pixel scale, sqrt(N) floor over the counted silhouette pixels, the two sub-pixel results
import math  # noqa: E402
mmpx = 1000 / C.px_per_m(128)
sa = load("hard_softargmax")
sil = load("", "silhouette_pixels.json")
px, pin = sil["pixels"], sil["pinhole_px2"]
for want in [f"{mmpx:.2f} mm/px was written down as a hard floor",
             f"the cube covers about {round(px['median'], -1):.0f}",
             f"silhouette pixels ({px['min']} to {px['max']} on the {sil['images']} `easy` val renders, median {px['median']:.0f},",
             f"{pin['at_cube_centre_plane']:.0f} is the cube's footprint at the plane of its centre",
             f"which alone is {pin['top_face']:.0f} px",
             f"a ~{mmpx / math.sqrt(px['median']):.2f} mm aggregate floor, not {mmpx:.2f} mm",
             f"({v2['xy_median_mm']:.2f} mm) and the CNN ({sa['xy_median_mm']:.2f} mm) legitimately sit below one pixel"]:
    check(f"RESULTS correction {want[:30]}", want in res, want)

# docs/RESULTS.md setup constants (common.py) and the retrained easy row (easy_softargmax/metrics.json)
for want in [f"Sampled in `+-{C.XY_RANGE} m`.",
             f"`{C.px_per_m(128):.1f} px/m`, i.e. **1 px = {mmpx:.2f} mm**.",
             f"the new number — {load('easy_softargmax')['xy_median_mm']:.2f} mm against 0.47 before"]:
    check(f"RESULTS setup {want[:30]}", want in res, want)

# The size of the CNN's lead over the calibrated baseline, and the corrected "after" column (2026-12-23)
lead = v2["xy_median_mm"] / soft["xy_median_mm"]
sat_e, v2_e = load("baseline_sat_easy"), load("baseline_v2_easy")
after = lambda m: f"{m['xy_median_mm']:.2f} / {m['xy_p95_mm']:.2f} mm |"   # noqa: E731
for want in [f"leads it by {lead:.1f}x in median position ({soft['xy_median_mm']:.2f} against {v2['xy_median_mm']:.2f} mm)",
             f"lead is small: {lead:.1f}x in median position",
             f"| CNN lead over v2, hard | 3.3x | {lead:.1f}x |",
             f"looks {sat['xy_median_mm'] / soft['xy_median_mm']:.1f}x better; against the calibrated one it is {lead:.1f}x better",
             f"yaw tail is {v2['yaw_p95_deg'] / soft['yaw_p95_deg']:.1f}x apart",
             f"ties the calibrated baseline on the median ({flat['xy_median_mm']:.2f} against {v2['xy_median_mm']:.2f} mm)",
             f"worse at p95 ({flat['xy_p95_mm']:.2f} against {v2['xy_p95_mm']:.2f} mm)",
             f"only its p95 yaw is better ({flat['yaw_p95_deg']:.2f} against {v2['yaw_p95_deg']:.2f} deg)",
             f"as `easy` ({sat['xy_median_mm']:.2f} against {sat_e['xy_median_mm']:.2f} mm)",
             f"worse than the calibrated OpenCV baseline ({v2['xy_median_mm']:.2f} mm)",
             f"3.48 / 6.07 mm | {after(red)}", f"3.41 / 5.57 mm | {after(sat)}",
             f"1.91 / 2.89 mm | {after(v2)}", f"1.94 / 2.84 mm | {after(v2_e)}"]:
    check(f"CNN lead: {want[:45]}", want in " ".join(LINES), want)
check("INT8 median really is worse than the calibrated baseline", q0["int8"]["xy_median_mm"] > v2["xy_median_mm"])

print("training seeds: runs/seed_spread.json against each run, the rule of docs/SEEDS_PLAN.md, and both tables")
METRICS = ("xy_median_mm", "xy_p95_mm", "yaw_median_deg", "yaw_p95_deg", "radial_bias_mm")
same = lambda a, b: all(math.isclose(a[k], b[k], rel_tol=1e-5, abs_tol=1e-6) for k in METRICS)   # noqa: E731
runs5 = [load("hard_softargmax" + (f"_s{s}" if s else "")) for s in range(5)]
check("five seeds, same settings but the seed", [r["train_seed"] for r in spread["rows"]] == [r["args"]["seed"] for r in runs5] == list(range(5))
      and all({**r["args"], "seed": 0} == soft["args"] for r in runs5))
check("scores equal the training runs' own", all(same(r, m) for r, m in zip(spread["rows"], runs5)) and same(spread["baseline"], v2))
mean = sum(meds) / 5
sd = math.sqrt(sum((x - mean) ** 2 for x in meds) / 4)
t_lo, t_hi = mean - 2.776445 * sd / math.sqrt(5), mean + 2.776445 * sd / math.sqrt(5)
wins, base_mm = sum(r["lead_ci95_mm"][0] > 0 for r in spread["rows"]), v2["xy_median_mm"]
rule = "goes" if mean >= base_mm or 5 - wins >= 3 else "stays" if wins == 5 and t_hi < base_mm else "weakens"
check("rule gives the published outcome", rule == spread["claim"] == "stays" and "the claim stays" in
      open(os.path.join(HERE, "docs", "SEEDS_PLAN.md"), encoding="utf-8").read(), rule)
want = [f"| {r['train_seed']}{'' if r['train_seed'] else ' (published)'} | {r['xy_median_mm']:.2f} mm | {r['lead_mm']:.2f} mm, "
        f"{r['lead_ci95_mm'][0]:.2f} to {r['lead_ci95_mm'][1]:.2f} | {100 * r['share_closer']:.0f}% of images | {r['xy_p95_mm']:.2f} | "
        f"{r['yaw_median_deg']:.2f} deg | {r['yaw_p95_deg']:.2f} |" for r in spread["rows"]]
want.append(f"| calibrated OpenCV | {base_mm:.2f} mm | | | {v2['xy_p95_mm']:.2f} | {v2['yaw_median_deg']:.2f} deg | {v2['yaw_p95_deg']:.2f} |")
check("seed tables in README and RESULTS", all(LINES.count(w) == 2 for w in want), f"{[w for w in want if LINES.count(w) != 2]}")
leads, s4 = [r["lead_mm"] for r in spread["rows"]], spread["rows"][4]
for w in [f"with all five training seeds, by {min(leads):.2f} to {max(leads):.2f} mm on the same 2,000 images",
          f"the average median error is {mean:.2f} mm (95 % interval over seeds {t_lo:.2f} to {t_hi:.2f})",
          f"seed 4 is level with OpenCV ({s4['xy_p95_mm']:.2f} against {v2['xy_p95_mm']:.2f} mm)",
          f"mean of the five medians is {mean:.3f} mm, 95 % t interval {t_lo:.2f} to {t_hi:.2f} mm, below the baseline's {base_mm:.3f} mm: "
          f"a mean lead of {base_mm / mean:.1f}x", f"The four new seeds alone give {sum(meds[1:]) / 4:.3f} mm",
          f"from {base_mm / max(meds):.1f}x (seed 4) to {base_mm / min(meds):.1f}x (seed 2)",
          f"by {v2['yaw_p95_deg'] / max(r['yaw_p95_deg'] for r in spread['rows']):.1f}x or more",
          f"seed 4 only by {v2['xy_p95_mm'] - s4['xy_p95_mm']:.2f} mm",
          f"lower than OpenCV with {sum(r['yaw_median_deg'] < v2['yaw_median_deg'] for r in spread['rows'])} of 5 seeds"]:
    check(f"seeds: {w[:45]}", w in " ".join(" ".join(LINES).split()), w)
check("every seed is below the flatten head", max(meds) < flat["xy_median_mm"])

# README numbers that only RESULTS.md copies or nothing guarded (found by changing each README number in turn)
with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
    README = f.read()
o, lat = onnx["onnx"], onnx["latency_ms"]
for th in sorted(lat, key=int):
    label = f"same, ONNX Runtime, {th} thread{'s' if int(th) > 1 else ''}"
    rows = [l for l in README.splitlines() if l.startswith(f"| {label} |")]
    cells = [c.strip().strip("*") for c in rows[0].strip().strip("|").split("|")][1:8] if len(rows) == 1 else []
    check(f"README has the row '{label}' (thread counts of onnx_report.json)",
          cells == [f"{soft['params'] // 1000}k", "`hard`", "100%", f"{o['xy_median_mm']:.2f} mm", f"{o['xy_p95_mm']:.2f}",
                    f"{o['yaw_median_deg']:.2f} deg", f"{o['yaw_p95_deg']:.2f}"], f"{len(rows)} row(s): {cells}")
check("README sentence under the table: p95 of baseline and CNN, flatten-head median",
      f"{v2['xy_p95_mm']:.2f} to {soft['xy_p95_mm']:.2f} mm at p95" in README
      and f"only ties it on the median ({flat['xy_median_mm']:.2f} mm)" in README and flat["xy_p95_mm"] > v2["xy_p95_mm"])
with open(os.path.join(HERE, "scripts", "make_demo.py")) as f:
    n_demo = re.search(r"^N, SCALE, BAR = (\d+),", f.read(), re.M).group(1)
check("README demo caption: number of images (scripts/make_demo.py)", f"on the first {n_demo} `hard` val images" in README)

# docs/RESULTS.md and docs/SEEDS_PLAN.md sentences that no check read (found by changing each number in turn)
with open(os.path.join(HERE, "docs", "RESULTS.md"), encoding="utf-8") as f:
    RES_LINES = f.read().splitlines()
with open(os.path.join(HERE, "docs", "SEEDS_PLAN.md"), encoding="utf-8") as f:
    plan = " ".join(f.read().split())
sat_easy, soft_easy = load("baseline_sat_easy"), load("easy_softargmax")
diff_txt = f"{onnx['max_abs_diff']:.1e}".replace("e-0", "e-")
lead = v2["xy_median_mm"] / soft["xy_median_mm"]
seen = 100 * red["detected"] / red["n"]
with open(os.path.join(HERE, "scripts", "seed_spread.py")) as f:
    n_boot = int(re.search(r"N_BOOT = \(.*?\), [\d.]+, ([\d_]+)", f.read()).group(1))
for name, want in [
    ("summary: medians", f"It reaches {soft['xy_median_mm']:.2f} mm against {v2['xy_median_mm']:.2f} mm."),
    ("summary: parity and PyTorch time", f"(max abs diff `{diff_txt}`) run at {MS['cnn_softargmax_torch']:.2f} ms in PyTorch eager on 8 threads"),
    ("half a pixel in mm", f"half a pixel ({mmpx / 2:.2f} mm) off"),
    ("top face nearer", f"the camera sees the top face, {100 * C.CUBE_HALF:.0f} cm nearer"),
    ("bootstrap sentence", f"resamples the {spread['n_val']:,} val images {n_boot:,} times"),
    ("flatten head against the five seeds", f"All five soft-argmax medians are below the flatten head's {flat['xy_median_mm']:.2f} mm"),
    ("point 1: missed share", f"misses {100 - seen:.0f}% of `hard` while its accuracy on the surviving {seen:.0f}% looks unchanged"),
    ("point 2: easy against hard", f"gives 100% detection on `hard` with about the same error as `easy` "
                                   f"({sat['xy_median_mm']:.2f} against {sat_easy['xy_median_mm']:.2f} mm)"),
    ("point 3: bias left", f"leaves {v2['radial_bias_mm']:+.2f} mm of it"),
    ("point 5: flatten head against the baseline",
     f"only ties the calibrated baseline ({v2['xy_median_mm']:.2f} mm) and has a worse p95, {flat['xy_p95_mm']:.2f} against "
     f"{v2['xy_p95_mm']:.2f} mm; only its p95 yaw is better ({flat['yaw_p95_deg']:.2f} against {v2['yaw_p95_deg']:.2f} deg)"),
    ("point 6: accuracy ratio", f"being {lead:.1f}x more accurate"),
    ("point 7: parity and PyTorch time", f"(max abs diff `{diff_txt}`, task metrics unchanged to two decimals): PyTorch eager needs "
                                         f"{MS['cnn_softargmax_torch']:.2f} ms on 8 threads"),
]:
    check(f"RESULTS {name}", want in res, want)
check("RESULTS: the numbers behind those sentences", sat["detected"] == sat["n"] and max(meds) < flat["xy_median_mm"]
      and flat["xy_p95_mm"] > v2["xy_p95_mm"] and flat["yaw_p95_deg"] < v2["yaw_p95_deg"])
for th in sorted(lat, key=int):
    label = f"same, ONNX Runtime, {th} thread{'s' if int(th) > 1 else ''}"
    rows = [l for l in RES_LINES if l.startswith(f"| {label} |")]
    check(f"RESULTS has one row '{label}', with the bias of the exported graph",
          len(rows) == 1 and f"| {o['radial_bias_mm']:+.2f} mm |" in rows[0], f"{len(rows)} row(s), want {o['radial_bias_mm']:+.2f} mm")
for name, want in [
    ("claim under test", f"{soft['xy_median_mm']:.2f} against {v2['xy_median_mm']:.2f} mm, {lead:.1f}x."),
    ("baseline median", f"median of {spread['baseline']['xy_median_mm']:.3f} mm."),
    ("p95 claims", f"p95 position ({soft['xy_p95_mm']:.2f} against {v2['xy_p95_mm']:.2f} mm) and p95 yaw "
                   f"({soft['yaw_p95_deg']:.2f} against {v2['yaw_p95_deg']:.2f} deg)"),
    ("rows that keep one seed", f"The flatten head ({flat['xy_median_mm']:.2f} mm) and the `easy` row ({soft_easy['xy_median_mm']:.2f} mm) keep one seed"),
    ("bootstrap size", f"a 95 % interval from {n_boot:,} bootstrap"),
    ("val images", f"on the same {spread['n_val']:,} `hard` val images"),
]:
    check(f"SEEDS_PLAN {name}", want in plan, want)

# Half a pixel in millimetres (the correction of 2026-12-23), the final epoch and train.py's defaults.
half_px = f"{0.5 * 1000 / C.px_per_m(128):.2f}"
check("half a pixel in mm, README and RESULTS", "one 128x128 MuJoCo render" in text and f"lost half a pixel ({half_px} mm) in each image axis" in text
      and f"half a pixel ({half_px} mm) off in `u` and in `v`" in res, half_px)
last = load("hard_softargmax")
check("RESULTS: the final epoch", last["epoch"] == last["args"]["epochs"] and f"settled on the final epoch ({last['epoch']})" in res)
with open(os.path.join(HERE, "train.py")) as f:
    train = f.read()
dflt = lambda name: re.search(rf'add_argument\("--{name}".*default=("?)(\w+)\1', train).group(2)
check("RESULTS: train.py defaults", dflt("head") == "flat" and f"defaults are not these runs': {dflt('epochs')} epochs, flatten head)" in res)

# RESULTS.md table: parameter cells; every latency cell of both pages, the diagram and the ratios in the text from runs/latency.json.
def cells_of(label, regime, lines=RES_LINES, n=10):
    rows = [[c.strip().replace("*", "") for c in l.strip().strip("|").split("|")] for l in lines if l.startswith("| ")]
    return next(r for r in rows if r[0] == label and len(r) == n and r[2] == f"`{regime}`")


second = load("", "latency_run2.json")
check("latency runs: quiet, 8 PyTorch threads, batch 1, the same libraries", all(
    x["conditions"]["quiet"] and x["conditions"]["torch_threads"] == 8 and x["batch"] == 1 for x in (LAT, second))
    and all(LAT["conditions"][k] == second["conditions"][k] for k in ("cpu", "torch", "onnxruntime", "opencv", "calls_per_block")))
for label, row in (("OpenCV, fixed red hue", "opencv_red"), ("OpenCV, saturation", "opencv_sat"), ("v2 OpenCV + 1 calibrated scalar", "opencv_v2"),
                   ("CNN, flatten head", "cnn_flat_torch"), ("CNN, soft-argmax head", "cnn_softargmax_torch"),
                   ("same, ONNX Runtime, 1 thread", "cnn_softargmax_onnx_1t"), ("same, ONNX Runtime, 8 threads", "cnn_softargmax_onnx_8t")):
    got = (cells_of(label, "hard", README.splitlines(), 9)[8], cells_of(label, "hard")[9])
    check(f"latency cells, README and RESULTS: {label}", set(got) == {f"{MS[row]:.2f} ms"}, f"{got} vs {MS[row]:.2f} ms")
for label in ("OpenCV, saturation", "v2 OpenCV + 1 calibrated scalar", "CNN, soft-argmax head"):
    check(f"no latency cell for the easy row: {label}", cells_of(label, "easy")[9] == "–")
for label, regime, m in (("CNN, flatten head", "hard", flat), ("CNN, soft-argmax head", "hard", soft), ("CNN, soft-argmax head", "easy", soft_easy)):
    check(f"RESULTS {label} ({regime}): params", cells_of(label, regime)[1] == f"{m['params'] // 1000}k")
for label, regime, n in (("OpenCV, fixed red hue", "hard", "0"), ("OpenCV, saturation", "easy", "0"), ("OpenCV, saturation", "hard", "0"),
                         ("v2 OpenCV + 1 calibrated scalar", "easy", "1"), ("v2 OpenCV + 1 calibrated scalar", "hard", "1")):
    check(f"RESULTS {label} ({regime}): fitted parameters", cells_of(label, regime)[1] == n)
cv, one, eight, eager, head = (MS[k] for k in ("opencv_v2", "cnn_softargmax_onnx_1t", "cnn_softargmax_onnx_8t", "cnn_softargmax_torch", "cnn_flat_torch"))
moved = {k: abs(second["rows"][k]["ms"] / MS[k] - 1) for k in MS}
most = sorted(moved.values())
loop = {n: sorted(load(f"hard_softargmax_s{s}")["latency_ms"] for s in (1, 2, 3, 4)) if n == 4 else [soft["latency_ms"], soft_easy["latency_ms"]] for n in (4, 8)}
agrees = f"agrees within {math.ceil(100 * most[-2])}% on six rows and within {math.ceil(100 * most[-1])}% on the 8-thread ONNX row"
after = (f"gave {loop[8][0]:.2f} and {loop[8][1]:.2f} ms after its two training runs on 8 threads and "
         f"{loop[4][0]:.2f} to {loop[4][-1]:.2f} ms after the four on 4 threads")
blocks = f"median of {LAT['rows']['opencv_v2']['blocks']} blocks of {LAT['conditions']['calls_per_block']} calls"
check("only the 8-thread ONNX row moved by more than 3% between the two runs", most[-2] < 0.03 < moved["cnn_softargmax_onnx_8t"] == most[-1])
eager1, head1 = MS1["cnn_softargmax_torch"], MS1["cnn_flat_torch"]
one1 = MS1["cnn_softargmax_onnx_1t"]
check("one-thread run: quiet, 1 PyTorch thread, same libraries", LAT1["conditions"]["quiet"] and LAT1["conditions"]["torch_threads"] == 1
      and all(LAT["conditions"][k] == LAT1["conditions"][k] for k in ("cpu", "torch", "onnxruntime", "opencv", "calls_per_block", "date")))
check("rows without PyTorch agree within 3% between the 8-thread and the one-thread run",
      max(abs(MS1[k] / MS[k] - 1) for k in MS if not k.endswith("_torch")) < 0.03 and sum(not k.endswith("_torch") for k in MS) == 5)
check("the head saves more than the runtime on 8 threads, less on one; the flatten head is slower on 8", head / eager > eager / eight
      and head1 / eager1 < eager1 / one1 and head1 < head)
for name, page, want in [
    ("README opening: about 0.2 ms", README, f"in about {one:.1f} ms on one thread through ONNX Runtime"),
    ("README diagram: first baseline", README, f"{MS['opencv_sat']:.2f}–{MS['opencv_red']:.2f} ms\"]"),
    ("README diagram: calibrated baseline", README, f"{v2['xy_median_mm']:.2f} mm median, p95 {v2['xy_p95_mm']:.2f} mm<br/>{cv:.2f} ms\"]"),
    ("README diagram: ONNX", README, f"<br/>{one:.2f} ms on 1 thread, {eight:.2f} ms on 8\"]"),
    ("README note: blocks", README, blocks),
    ("README note: second run", README, agrees),
    ("README note: old cells", README, f"said {flat['latency_ms']:.2f} and {soft['latency_ms']:.2f} ms before"),
    ("README note: the training loop", README, after),
    ("RESULTS correction: blocks", res, blocks),
    ("RESULTS correction: second run", res, agrees),
    ("RESULTS correction: old cells", res, f"{flat['latency_ms']:.2f} and {soft['latency_ms']:.2f} ms for the two heads"),
    ("RESULTS correction: the training loop", res, after),
    ("README note: PyTorch on one thread", README, f"the flatten head needs {head1:.2f} ms and the soft-argmax head {eager1:.2f} ms: the flatten head is slower on 8 threads than on one"),
    ("RESULTS thread table: 8", res, f"| 8 threads | {head:.2f} ms | {eager:.2f} ms | {eight:.2f} ms | {head / eager:.1f}x | {eager / eight:.1f}x |"),
    ("RESULTS thread table: 1", res, f"| 1 thread | {head1:.2f} ms | {eager1:.2f} ms | {one1:.2f} ms | {head1 / eager1:.1f}x | {eager1 / one1:.1f}x |"),
    ("RESULTS: flatten head on 8 threads against one", res, f"The flatten head is {head / head1:.1f}x slower on 8 threads than on one"),
    ("summary: ONNX times", res, f"{one:.2f} ms in ONNX Runtime on one thread and {eight:.2f} ms on eight: {eager / eight:.1f}x on equal terms at eight threads, "
                                 f"{eager1 / one1:.1f}x at one (PyTorch {eager1:.2f} ms)"),
    ("summary: OpenCV", res, f"needs only {cv:.3f} ms, so its speed advantage shrinks from {eager / cv:.1f}x to {one / cv:.1f}x"),
    ("point 5: size and speed", res, f"**{flat['params'] / soft['params']:.0f}x smaller, more accurate, and faster** ({head / eager:.1f}x in PyTorch on 8 threads, {head1 / eager1:.1f}x on one)"),
    ("point 6: OpenCV against PyTorch", res, f"still {eager / cv:.1f}x faster.** {cv:.3f} ms against {eager:.3f} ms per image"),
    ("point 7: ONNX times", res, f"ONNX Runtime needs **{one:.2f} ms on one thread** and {eight:.2f} ms on eight. On equal terms that is {eager / eight:.1f}x at eight threads "
                                 f"and {eager1 / one1:.1f}x at one, where PyTorch needs {eager1:.2f} ms"),
    ("point 7: share of the framework", res, f"it was {100 * (1 - eight / eager):.0f}% of the time on eight threads and {100 * (1 - one1 / eager1):.0f}% on one"),
    ("point 7: OpenCV against ONNX", res, f"shrinks from {eager / cv:.1f}x to {one / cv:.1f}x ({cv:.3f} ms vs {one:.3f} ms, both single-threaded)"),
    ("point 7: ONNX file", res, f"ONNX file at {one:.2f} ms"),
    ("correction of the easy latency", res, f"said {soft['latency_ms']:.2f} ms, the `hard` row's number; its own run file (retrained 2026-09-06) says {soft_easy['latency_ms']:.2f} ms"),
]:
    check(name, want in page, want)

# docs numbers no check read (second sweep): the half-pixel correction, setup counts, the plan's command and rule
half = load("", "half_pixel.json")          # scripts/half_pixel_check.py
for row, run in (("hard_red", red), ("hard_sat", sat), ("hard_sat_calibrated", v2), ("easy_sat", sat_e), ("easy_sat_calibrated", v2_e)):
    check(f"half_pixel.json 'after' is the published run: {row}", all(math.isclose(half[row]["after"][k], run[k], rel_tol=1e-6)
                                                                     for k in ("xy_median_mm", "xy_p95_mm")))
pair = lambda row: f"{half[row]['before']['xy_median_mm']:.2f} / {half[row]['before']['xy_p95_mm']:.2f} mm"   # noqa: E731
(bx, by), left = half["hard_sat_calibrated"]["before"]["signed_mean_mm"], max(map(abs, half["hard_sat_calibrated"]["after"]["signed_mean_mm"]))
rule_col = "| `val`, median / p95 xy | before | after |"
speed = load("", "training_speed.json")   # the img/s column of the one kept training log
ips = speed["images_per_s"]
best, last10 = max(ips), sum(ips[-10:]) / 10
flag_pct = re.search(r"if drop > (\d+)", train).group(1)
new_seeds = [r["train_seed"] for r in spread["rows"] if r["train_seed"]]
for name, want in [
    ("correction table: before", f"{rule_col} |---|---|---| | fixed red hue, hard | {pair('hard_red')} |"),
    ("correction table: saturation", f"| saturation, hard | {pair('hard_sat')} |"),
    ("correction table: v2 hard", f"| calibrated (v2), hard | {pair('hard_sat_calibrated')} |"),
    ("correction table: v2 easy", f"| calibrated (v2), easy | {pair('easy_sat_calibrated')} |"),
    ("correction: lead before", f"| CNN lead over v2, hard | {half['hard_sat_calibrated']['before']['xy_median_mm'] / soft['xy_median_mm']:.1f}x |"),
    ("correction: signed error", f"({bx:+.2f} and {by:+.2f} mm before, under {math.ceil(100 * left) / 100:.2f} mm after, v2 on `hard`;"),
    ("correction: old easy row", f"with the old code ({pair('easy_sat')},"),
    ("old silhouette claim", f'"roughly 480" pixels and ~{sil["sqrt_n_floor_mm"]["with_480"]:.2f} mm'),
    ("val size", f"`val` split, n={spread['n_val']},"),
    ("training speed", f"{speed['date']}, {speed['threads']} threads, `runs/training_speed.json`): {ips[0]:,.0f} img/s in epoch 1, {best:,.0f} at best "
                       f"(epoch {ips.index(best) + 1}), {last10:,.0f} on average over the last ten epochs, {100 * (1 - last10 / best):.0f}% below the best. "
                       f"The {len(ips)} epochs add up to {sum(speed['train_images'] / x for x in ips) / 60:.1f} minutes."),
    ("throttle flag", f"flags one that is >{flag_pct}% slower than epoch 1; in this run no epoch was (the slowest: {100 * (1 - min(ips) / ips[0]):.0f}%)"),
    ("extra seeds", f"times, seeds {new_seeds[0]} to {new_seeds[-1]}, with the same command"),
]:
    check(f"RESULTS {name}", want in res, want)
old3 = [half[r]["before"]["xy_median_mm"] for r in ("hard_red", "hard_sat", "hard_sat_calibrated")]
check("README correction: old rows and old lead", f"The OpenCV rows were {old3[0]:.2f}, {old3[1]:.2f} and {old3[2]:.2f} mm until this date" in README
      and f"made the CNN look {old3[2] / soft['xy_median_mm']:.1f}x better instead of {lead:.1f}x" in README, f"{old3}")
check("training speed: the run it names", len(ips) == load("easy_softargmax")["args"]["epochs"] and min(ips) > (1 - int(flag_pct) / 100) * ips[0]
      and speed["train_images"] == n_default)
a0 = soft["args"]
for name, want in [
    ("seeds", f"Training seeds **{', '.join(map(str, new_seeds[:-1]))} and {new_seeds[-1]}**"),
    ("command", f"`train.py --regime {a0['regime']} --head {a0['head']} --epochs {a0['epochs']} --bs {a0['bs']} --lr {a0['lr']:g} --seed S`"),
    ("images per seed", f"so {n_default * a0['epochs']:,} images and {a0['epochs']} val passes"),
    ("degrees of freedom", f"95 % t interval ({len(spread['rows']) - 1} degrees of freedom)"),
    ("rule, first line", f"or 3 or more of the {len(spread['rows'])} seeds are not wins | **goes**"),
    ("rule, second line", f"| all {len(spread['rows'])} seeds are wins, and the t interval ends below the baseline | **stays**, with the mean ratio over "
                          f"seeds instead of {lead:.1f}x |"),
]:
    check(f"SEEDS_PLAN {name}", want in plan, want)

print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all passed'}")
raise SystemExit(1 if FAILED else 0)
