#!/usr/bin/env python
"""Real cost of the loop budget, KV completion included (CPU only; reuses saved results, no new accuracy runs).

Budget = serial loops S = sum_t d_t. A token that goes to loop k needs loop-k keys and values of every earlier
token; tokens that stopped earlier must have them completed. With completion on demand (decode_deferred in
ouro_exit.py) every position t ends up computed to W_t = max_{s>=t} d_s loops, so the total is W = sum_t W_t.

Eval files keep only how many tokens stopped at 2/3/4 loops, not their order, so per trace:
  lower bound  deep tokens first: W = S;
  upper bound  one token of the deepest depth last: W = T * max depth;
  random order E[last position of m tokens among T] = m (T + 1) / (m + 1):  W = 2T + sum_{k=3,4} m_k (T+1)/(m_k+1),
               m_k = tokens with d >= k.
Fixed depths: W = S.

Accuracy vs cost: fixed depths come from the motivation traces (no budget in the prompt, answer at the same depth),
each cut c giving accuracy and actual mean serial loops d * mean(min(length, c)). A gated run is compared with the
best fixed depth at the same cost x, the fixed-depth curve interpolated in log cost between measured cuts; per-question
values make a paired bootstrap possible (questions resampled within each benchmark). Time is modelled as
kappa * S for a gated run and S for a fixed depth (kappa = gated ms per serial loop / fixed ms per serial loop,
to be measured, step 2); the break-even kappa is where the gated run stops leading.

  python experiments/ouro_cost.py            # writes results/ouro-paper/cost.json and two figures
"""

from __future__ import annotations

import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path

R = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro")
OUT = Path("results/ouro-paper")
CUTS = [512, 1024, 2048, 4096, 8192, 16384, 32768]
BENCHES = ["aime-2024", "aime-2025", "amc-2023", "math-500", "olympiad"]
KAPPAS = [1.0, 1.1, 1.15, 1.2, 1.24, 1.25, 1.3, 1.4, 1.5]
GATED = {
    "4096 original + gate": "rl-4096/test/base/*/gate/*.jsonl",
    "4096 fixed-2 RL + gate (q 0.2857)": "rl-4096/test/fixed2-200/*/gate/*.jsonl",
    "4096 fixed-2 RL + gate (q 0.2)": "rl-4096/test/fixed2-200-q0.2/*/gate/*.jsonl",
    "4096 softgate + gate": "rl-4096/test/softgate-175/*/gate/*.jsonl",
    "16k original + gate": "test-16k/base/*/gate/*.jsonl",
    "16k 4096 fixed-2 RL + gate": "test-16k/r2-4096/*/gate/*.jsonl",
    "16k softgate warm step 100": "test-16k/sgwarm100/*/gate/*.jsonl",
}
FIXED_RUNS = {
    "4096 original fixed 2": "rl-4096/test/base/*/2/*.jsonl",
    "4096 fixed-2 RL": "rl-4096/test/fixed2-200/*/2/*.jsonl",
    "16k original fixed 2": "test-16k/base/*/2/*.jsonl",
}


def bench(q):
    return next(b for b in BENCHES if q.startswith(b))


def five(values):
    """values: {trace key: number} -> mean over the 5 benchmarks of per-benchmark means."""
    per = defaultdict(list)
    for k, v in values.items():
        per[bench(k)].append(v)
    return sum(sum(x) / len(x) for x in per.values()) / len(per)


def load(pattern):
    out = {}
    for f in glob.glob(str(R / pattern)):
        for line in open(f):
            r = json.loads(line)
            out[r["key"]] = r
    return out


def costs(r):
    n2, n3, n4 = r["depth counts"]
    t = n2 + n3 + n4
    s = 2 * n2 + 3 * n3 + 4 * n4
    top = 4 if n4 else 3 if n3 else 2
    rand = 2 * t + sum(m * (t + 1) / (m + 1) for m in (n3 + n4, n4) if m)
    rand3 = 2 * t + ((n3 + n4) * (t + 1) / (n3 + n4 + 1) if n3 + n4 else 0)  # if loop 4 were never used (cap 3)
    return {"T": t, "S": s, "W low": s, "W high": t * top, "W random": rand, "W random, cap 3 loops": rand3,
            "4-loop tokens %": 100 * n4 / max(t, 1), "deeper tokens %": 100 * (n3 + n4) / max(t, 1)}


def per_question(values):
    per = defaultdict(list)
    for k, v in values.items():
        per[k.split("/")[0]].append(v)
    return {q: sum(v) / len(v) for q, v in per.items()}


def five_q(qvals):
    per = defaultdict(list)
    for q, v in qvals.items():
        per[bench(q)].append(v)
    return sum(sum(x) / len(x) for x in per.values()) / len(per)


def bootstrap(qdiff, draws=2000, seed=0):
    per = defaultdict(list)
    for q, v in qdiff.items():
        per[bench(q)].append(v)
    rng, stats = random.Random(seed), []
    for _ in range(draws):
        stats.append(sum(sum(rng.choice(v) for _ in v) / len(v) for v in per.values()) / len(per))
    stats.sort()
    return [round(100 * five_q(qdiff), 1), round(100 * stats[int(0.025 * draws)], 1),
            round(100 * stats[int(0.975 * draws)], 1)]


def fixed_curves():
    """Per depth: list of (mean serial loops, 5-benchmark accuracy, per-question accuracy) at each cut."""
    rows = json.loads((OUT / "motivation-rows.json").read_text())
    curves = {}
    for d in (2, 3, 4):
        rs = rows[f"ouro14-d{d}"]
        pts = []
        for i, c in enumerate(CUTS):
            loops = five({r["key"]: d * min(r["length"], c) for r in rs})
            right = {r["key"]: float(r["right"][i]) for r in rs}
            pts.append((loops, 100 * five(right), per_question(right)))
        curves[d] = pts
    return curves


def fixed_at(curve, x):
    """Interpolate (log cost) the per-question accuracy of one fixed depth at mean cost x; None outside the range."""
    if x < curve[0][0] or x > curve[-1][0]:
        return None
    for (x0, a0, q0), (x1, a1, q1) in zip(curve, curve[1:]):
        if x0 <= x <= x1:
            w = 0.0 if x1 == x0 else (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return {q: q0[q] + w * (q1[q] - q0[q]) for q in q0}


def best_fixed(curves, x):
    best = None
    for d, curve in curves.items():
        qv = fixed_at(curve, x)
        if qv is not None and (best is None or five_q(qv) > five_q(best[1])):
            best = (d, qv)
    return best


def compare(curves, gated_q, x):
    best = best_fixed(curves, x)
    if best is None:
        return None
    d, qv = best
    diff = {q: gated_q[q] - qv[q] for q in gated_q if q in qv}
    return {"best fixed depth": d, "best fixed accuracy": round(100 * five_q(qv), 1), "gated minus best": bootstrap(diff)}


def break_even(curves, gated_q, s):
    """Smallest kappa (step 0.01) at which the gated run no longer leads the best fixed depth at cost kappa * S."""
    acc = five_q(gated_q)
    k = 1.0
    while k <= 3.0:
        best = best_fixed(curves, k * s)
        if best is None:
            return None
        if five_q(best[1]) >= acc:
            return round(k, 2)
        k += 0.01
    return None


def main():
    curves = fixed_curves()
    report = {"fixed depth curves (motivation traces; mean serial loops = W, 5-benchmark accuracy)": {
        d: [[round(x), round(a, 1)] for x, a, _ in pts] for d, pts in curves.items()}}
    table, points = {}, {}
    for name, pattern in {**GATED, **FIXED_RUNS}.items():
        data = load(pattern)
        c = {k: costs(r) for k, r in data.items()}
        row = {"accuracy": round(100 * five({k: float(r["correct"]) for k, r in data.items()}), 1)}
        for field in ("T", "S", "W low", "W random", "W high", "W random, cap 3 loops", "4-loop tokens %", "deeper tokens %"):
            row[field] = round(five({k: v[field] for k, v in c.items()}), 1)
        row["W random / S"] = round(row["W random"] / row["S"], 3)
        # synchronous batching: a step lasts as many loops as the deepest row needs (completion of pending tokens
        # rides along in the same loop pass); depths independent across rows with the run's own shares
        p3, p4 = row["deeper tokens %"] / 100, row["4-loop tokens %"] / 100
        row["serial loops per token, synchronous batch B"] = {
            b: round(2 + (1 - (1 - p3) ** b) + (1 - (1 - p4) ** b), 2) for b in (1, 2, 4, 8, 16)}
        row["W high / S"] = round(row["W high"] / row["S"], 3)
        gq = per_question({k: float(r["correct"]) for k, r in data.items()})
        if name in GATED:
            row["same serial loops x kappa (time model): gated minus best fixed depth"] = {
                str(k): compare(curves, gq, k * row["S"]) for k in KAPPAS}
            # ratio r at which the best fixed depth at cost r * S catches up: the break-even kappa for time and,
            # equally, the break-even W / S for total loops
            row["break-even ratio (kappa for time, W/S for total loops)"] = break_even(curves, gq, row["S"])
            row["same total loops W: gated minus best fixed depth"] = {
                f: compare(curves, gq, row[f]) for f in ("W random", "W high")}
        table[name] = row
        points[name] = row
    report["runs"] = table
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    plot(curves, points)


def plot(curves, points, ms_per_loop=19.05, kappa=(1.10, 1.24)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {2: "#4C72B0", 3: "#55A868", 4: "#C44E52"}
    marks = {"original + gate": "o", "fixed-2 RL + gate (q 0.2857)": "s", "fixed-2 RL + gate (q 0.2)": "D",
             "softgate + gate": "*", "4096 fixed-2 RL + gate": "s", "softgate warm step 100": "*"}
    for axis in ("seconds", "W"):
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for d, pts in curves.items():
            xs = [x * (ms_per_loop / 1000 if axis == "seconds" else 1) for x, _, _ in pts]
            ax.plot(xs, [a for _, a, _ in pts], "-", color=colors[d], marker=".", label=f"fixed {d} loops")
        labels = {"4096 original + gate": ("orig+gate 4k", (6, -10)),
                  "4096 fixed-2 RL + gate (q 0.2857)": ("fix2RL+gate 4k", (6, -12)),
                  "4096 fixed-2 RL + gate (q 0.2)": ("fix2RL+gate q.2 4k", (6, -2)),
                  "4096 softgate + gate": ("softgate 4k", (-60, 6)),
                  "16k original + gate": ("orig+gate 16k", (6, 4)),
                  "16k 4096 fixed-2 RL + gate": ("fix2RL+gate 16k", (-30, -16)),
                  "16k softgate warm step 100": ("softgate 16k", (-70, 6))}
        scale = ms_per_loop / 1000 if axis == "seconds" else 1
        for name, row in points.items():
            if name not in labels:  # real fixed-2 runs: hollow markers, a check on the motivation curve
                ax.plot([row["S"] * scale], [row["accuracy"]], "o", mfc="none", color=colors[2], ms=7)
                continue
            mark = "*" if "softgate" in name else "s" if "fixed-2" in name else "o"
            if axis == "seconds":
                lo, hi = (k * row["S"] * scale for k in kappa)
                x = (lo + hi) / 2
                err = [[x - lo], [hi - x]]
            else:
                x, err = row["W random"], [[row["W random"] - row["W low"]], [row["W high"] - row["W random"]]]
            ax.errorbar([x], [row["accuracy"]], xerr=err, fmt=mark, color="black", ms=9 if mark == "*" else 5,
                        capsize=3)
            text, offset = labels[name]
            ax.annotate(text, (x, row["accuracy"]), fontsize=7, xytext=offset, textcoords="offset points")
        ax.set_xscale("log")
        ax.set_ylabel("accuracy (mean of 5 benchmarks, %)")
        if axis == "seconds":
            ax.set_xlabel(f"seconds per question, batch 1\n(PROVISIONAL: {ms_per_loop} ms/loop, gated kappa {kappa[0]}-{kappa[1]})", fontsize=8)
            ax.set_title("Accuracy vs wall-clock (reference speeds, to be replaced by step 2)", fontsize=9)
        else:
            ax.set_xlabel("total loops W per question, KV completion included\n(bars: lower/upper bound; hollow: real fixed-2 runs, original 4k/16k and fixed-2 RL 4k)", fontsize=8)
            ax.set_title("Accuracy vs total loops W", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(OUT / f"cost-accuracy-vs-{axis}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
