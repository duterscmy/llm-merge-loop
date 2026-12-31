"""R-3: threshold curve on the full 4096 test (budget in the prompt). Three models (original, fixed-2 RL step 200,
softgate step 175) at exit-gate quantile q in {0 (fixed depth 2), 0.1, 0.2, 0.2857, 0.4, 0.5}. CPU only.
Accuracy = mean over questions of per-question accuracy, per benchmark, then 5-benchmark mean; tokens / serial loops
(batch-1 latency proxy) / finish rate are 5-benchmark means of per-question means. Paired bootstrap 95% intervals over
questions (resampled within each benchmark, 10k draws) for softgate - original and softgate - fixed-2 RL at each q.
  python experiments/ouro_qcurve.py -> results/ouro-paper/qcurve-test.csv, results/ouro-paper/qcurve-test-diffs.csv
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

T = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096/test")
BENCH = ["aime-2024", "aime-2025", "amc-2023", "math-500", "olympiad"]
MODELS = {"base": "original", "fixed2-200": "fixed-2 RL", "softgate-175": "softgate"}
QS = [0.0, 0.1, 0.2, 0.2857, 0.4, 0.5]
PAIRS = [("softgate-175", "base"), ("softgate-175", "fixed2-200"), ("fixed2-200", "base")]


def files(model, q):
    if q == 0.0:
        return (T / model).glob("*/2/*.jsonl")
    if q == 0.2857:
        return (T / model).glob("*/gate/*.jsonl")
    return (T / f"{model}-q{q}").glob("*/gate/*.jsonl")


def load(model, q):
    rows = {}
    for f in files(model, q):
        for line in f.open():
            r = json.loads(line)
            rows[r["key"]] = r
    if len(rows) != 3762:
        return None
    per_q = defaultdict(list)
    for k, r in rows.items():
        per_q[k.split("/")[0]].append((r["correct"], r["tokens"], r["loops"], r["natural"]))
    return {k: np.mean(v, 0) for k, v in per_q.items()}


def main():
    data = {(m, q): load(m, q) for m in MODELS for q in QS}
    ref = next(d for d in data.values() if d)
    qs = {x: sorted(k for k in ref if k.rsplit("-", 1)[0] == x) for x in BENCH}
    rng = np.random.default_rng(0)
    draws = {x: rng.integers(0, len(qs[x]), (10000, len(qs[x]))) for x in BENCH}
    out = Path("results/ouro-paper")
    with (out / "qcurve-test.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "q", *BENCH, "mean_5", "mean_reasoning_tokens", "mean_serial_loops", "loops_per_token",
                    "pct_finished_thinking"])
        for (m, q), d in data.items():
            if d is None:
                print("incomplete", m, q)
                continue
            per = {x: np.mean([d[k] for k in qs[x]], 0) for x in BENCH}
            mean = np.mean(list(per.values()), 0)
            w.writerow([MODELS[m], q, *[round(100 * per[x][0], 1) for x in BENCH], round(100 * mean[0], 1),
                        round(mean[1]), round(mean[2]), round(mean[2] / mean[1], 3), round(100 * mean[3], 1)])
    with (out / "qcurve-test-diffs.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["q", "method", "minus", "diff", "ci_lo", "ci_hi", "verdict"])
        for q in QS:
            for a, b in PAIRS:
                if data[(a, q)] is None or data[(b, q)] is None:
                    continue
                diff = {x: np.array([data[(a, q)][k][0] - data[(b, q)][k][0] for k in qs[x]]) for x in BENCH}
                pt = 100 * np.mean([diff[x].mean() for x in BENCH])
                lo, hi = np.percentile(100 * np.mean([diff[x][draws[x]].mean(1) for x in BENCH], 0), [2.5, 97.5])
                verdict = "significant" if lo > 0 or hi < 0 else "no significant difference"
                w.writerow([q, MODELS[a], MODELS[b], round(pt, 1), round(lo, 1), round(hi, 1), verdict])
    print((out / "qcurve-test.csv").read_text())
    print((out / "qcurve-test-diffs.csv").read_text())


if __name__ == "__main__":
    main()
