"""Paired comparisons on the full 4096 test (3,762 traces) for the R-5 (length penalty) and E2 (original gate on the
softgate-trained model) runs. CPU only.
Accuracy = mean over questions of per-question accuracy, per benchmark, then 5-benchmark mean; tokens / serial loops
(batch-1 latency proxy) / finish rate are 5-benchmark means of per-question means. Paired bootstrap 95% intervals over
questions (resampled within each benchmark, 10k draws).
  python experiments/ouro_test_compare.py r5   -> results/ouro-paper/r5-lenpen-test.csv, r5-lenpen-test-diffs.csv
  python experiments/ouro_test_compare.py e2   -> results/ouro-paper/e2-origgate-test.csv, e2-origgate-test-diffs.csv
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

T = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096/test")
BENCH = ["aime-2024", "aime-2025", "amc-2023", "math-500", "olympiad"]
NAMES = {"base": "original", "fixed2-200": "fixed-2 RL", "softgate-175": "softgate", "lenpen-200": "lenpen",
         "softgate-175-origgate": "softgate + original gate"}
SETS = {
    "r5": {"out": "r5-lenpen-test",
           "runs": [(m, g) for g in ("gate", "2") for m in ("base", "fixed2-200", "softgate-175", "lenpen-200")],
           "pairs": [(("lenpen-200", g), (m, g)) for g in ("gate", "2") for m in ("base", "fixed2-200", "softgate-175")]},
    "e2": {"out": "e2-origgate-test",
           "runs": [("base", "gate"), ("softgate-175", "gate"), ("softgate-175-origgate", "gate")],
           "pairs": [(("softgate-175-origgate", "gate"), ("softgate-175", "gate")),
                     (("softgate-175-origgate", "gate"), ("base", "gate"))]},
}


def load(model, group):
    rows = {}
    for f in (T / model).glob(f"*/{group}/*.jsonl"):
        for line in f.open():
            r = json.loads(line)
            rows[r["key"]] = r
    if len(rows) != 3762:
        print("incomplete", model, group, len(rows))
        return None
    per_q = defaultdict(list)
    for k, r in rows.items():
        per_q[k.split("/")[0]].append((r["correct"], r["tokens"], r["loops"], r["natural"]))
    return {k: np.mean(v, 0) for k, v in per_q.items()}


def main(name):
    cfg = SETS[name]
    data = {run: load(*run) for run in cfg["runs"]}
    ref = next(d for d in data.values() if d)
    qs = {x: sorted(k for k in ref if k.rsplit("-", 1)[0] == x) for x in BENCH}
    rng = np.random.default_rng(0)
    draws = {x: rng.integers(0, len(qs[x]), (10000, len(qs[x]))) for x in BENCH}
    out = Path("results/ouro-paper")
    with (out / f"{cfg['out']}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "depth", *BENCH, "mean_5", "mean_reasoning_tokens", "mean_serial_loops",
                    "loops_per_token", "pct_finished_thinking"])
        for (m, g), d in data.items():
            if d is None:
                continue
            per = {x: np.mean([d[k] for k in qs[x]], 0) for x in BENCH}
            mean = np.mean(list(per.values()), 0)
            w.writerow([NAMES[m], "exit gate q=0.2857" if g == "gate" else "fixed 2", *[round(100 * per[x][0], 1)
                        for x in BENCH], round(100 * mean[0], 1), round(mean[1]), round(mean[2]),
                        round(mean[2] / mean[1], 3), round(100 * mean[3], 1)])
    with (out / f"{cfg['out']}-diffs.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "method", "minus", *BENCH, "diff", "ci_lo", "ci_hi", "verdict"])
        for a, b in cfg["pairs"]:
            if data[a] is None or data[b] is None:
                continue
            diff = {x: np.array([data[a][k][0] - data[b][k][0] for k in qs[x]]) for x in BENCH}
            pt = 100 * np.mean([diff[x].mean() for x in BENCH])
            lo, hi = np.percentile(100 * np.mean([diff[x][draws[x]].mean(1) for x in BENCH], 0), [2.5, 97.5])
            verdict = "significant" if lo > 0 or hi < 0 else "no significant difference"
            w.writerow(["exit gate q=0.2857" if a[1] == "gate" else "fixed 2", NAMES[a[0]], NAMES[b[0]],
                        *[round(100 * diff[x].mean(), 1) for x in BENCH], round(pt, 1), round(lo, 1), round(hi, 1),
                        verdict])
    print((out / f"{cfg['out']}.csv").read_text())
    print((out / f"{cfg['out']}-diffs.csv").read_text())


if __name__ == "__main__":
    main(sys.argv[1])
