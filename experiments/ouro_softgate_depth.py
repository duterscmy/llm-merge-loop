"""Depth use of softgate vs. the original model + exit gate, at budgets 4096 and 16384 (CPU only, existing eval records).

Models (both decoded with the exit gate, q = 0.2857, full 5-benchmark test set, budget in the prompt):
  base      original Ouro-1.4B-Thinking
  softgate  4096: softgate RL step 175; 16384: softgate continued at 16k from the 4096 step-175 checkpoint, step 100

Per trace: deep share = tokens at depth >= 3 / tokens; loops per token; tokens; finished (ended thinking before the budget).
Within a benchmark, metrics are averaged per question first, then over questions, except the "pooled" deep share and
loops per token, which are ratios of sums over all tokens of the benchmark. The reported value is the plain mean of the
5 benchmarks. Intervals: paired bootstrap over questions, resampled within each benchmark, the same draw for all four
(model, budget) cells, so differences and the interaction are paired.

Writes results/ouro-paper/findings-data/softgate_depth_{levels,diffs}.csv.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro")
RUNS = {("base", 4096): "rl-4096/test/base", ("softgate", 4096): "rl-4096/test/softgate-175",
        ("base", 16384): "test-16k/base", ("softgate", 16384): "test-16k/sgwarm100"}
BENCH = ["aime-2024", "aime-2025", "amc-2023", "math-500", "olympiad"]
METRICS = ["deep share (pooled tokens)", "deep share (mean of traces)", "loops per token", "tokens", "finished"]
OUT = Path("results/ouro-paper/findings-data")
DRAWS = 10000


def load(folder):
    rows = {}
    for f in sorted((R / folder).glob("*/gate/*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            rows[r["key"]] = r
    return rows


def per_question(rows):
    """benchmark -> question -> sums used by all metrics."""
    out = defaultdict(lambda: defaultdict(lambda: np.zeros(7)))
    for key, r in rows.items():
        q = key.split("/")[0]
        b = q.rsplit("-", 1)[0]
        d2, d3, d4 = r["depth counts"]
        t = r["tokens"]
        assert d2 + d3 + d4 == t and 2 * d2 + 3 * d3 + 4 * d4 == r["loops"]
        out[b][q] += [d3 + d4, t, r["loops"], (d3 + d4) / t if t else 0, t, r["natural"], 1]
    return out


def stats(x, w):
    """x: questions x 7 sums, w: draws x questions weights -> draws x metrics for one benchmark."""
    s = w @ x                                    # sums over (weighted) questions
    n = x[:, 6]
    m = w @ (x[:, 3:6] / n[:, None]) / w.sum(1, keepdims=True)  # per-question means, then over questions
    return np.stack([s[:, 0] / s[:, 1], m[:, 0], s[:, 2] / s[:, 1], m[:, 1], m[:, 2]], 1)


def main():
    data = {c: per_question(load(f)) for c, f in RUNS.items()}
    rng = np.random.default_rng(0)
    point, boot = {}, {}
    for b in BENCH:
        qs = sorted(data[("base", 4096)][b])
        assert all(sorted(data[c][b]) == qs for c in RUNS)
        idx = rng.integers(0, len(qs), (DRAWS, len(qs)))
        w = np.zeros((DRAWS, len(qs)))
        np.add.at(w, (np.arange(DRAWS)[:, None], idx), 1)
        for c in RUNS:
            x = np.array([data[c][b][q] for q in qs])
            point.setdefault(c, []).append(stats(x, np.ones((1, len(qs))))[0])
            boot.setdefault(c, []).append(stats(x, w))
    per_bench = {c: np.array(v) for c, v in point.items()}  # benchmarks x metrics
    point = {c: v.mean(0) for c, v in per_bench.items()}
    boot = {c: np.mean(v, 0) for c, v in boot.items()}  # draws x metrics, 5-benchmark mean

    OUT.mkdir(parents=True, exist_ok=True)
    scale = np.array([100, 100, 1, 1, 100])  # shares and finish rate in percent
    with open(OUT / "softgate_depth_levels.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["model", "budget", "benchmark", "metric", "value", "ci_lo", "ci_hi"])
        for (m, b), v in point.items():
            lo, hi = np.percentile(boot[(m, b)], [2.5, 97.5], 0)
            for i, name in enumerate(METRICS):
                out.writerow([m, b, "5-benchmark mean", name] + [round(float(z * scale[i]), 3) for z in (v[i], lo[i], hi[i])])
            for j, bench in enumerate(BENCH):
                for i, name in enumerate(METRICS):
                    out.writerow([m, b, bench, name, round(float(per_bench[(m, b)][j, i] * scale[i]), 3), "", ""])

    def row(name, metric_i, pt, bt):
        lo, hi = np.percentile(bt[:, metric_i], [2.5, 97.5])
        k = scale[metric_i]
        sig = "significant" if lo > 0 or hi < 0 else "no significant difference"
        return [name, METRICS[metric_i], round(float(pt[metric_i] * k), 3), round(float(lo * k), 3), round(float(hi * k), 3), sig]

    with open(OUT / "softgate_depth_diffs.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["contrast", "metric", "diff", "ci_lo", "ci_hi", "verdict"])
        for b in (4096, 16384):
            pt = point[("softgate", b)] - point[("base", b)]
            bt = boot[("softgate", b)] - boot[("base", b)]
            for i in range(len(METRICS)):
                out.writerow(row(f"softgate - base @ {b}", i, pt, bt))
        pt = (point[("softgate", 16384)] - point[("base", 16384)]) - (point[("softgate", 4096)] - point[("base", 4096)])
        bt = (boot[("softgate", 16384)] - boot[("base", 16384)]) - (boot[("softgate", 4096)] - boot[("base", 4096)])
        for i in range(len(METRICS)):
            out.writerow(row("interaction: (sg - base @ 16384) - (sg - base @ 4096)", i, pt, bt))

    print((OUT / "softgate_depth_diffs.csv").read_text())
    print("per benchmark (deep pooled %, loops/token):")
    for c, v in per_bench.items():
        print(c, [(round(r[0] * 100, 1), round(r[2], 3)) for r in v])


if __name__ == "__main__":
    main()
