"""R-11 dev comparison: mixed-budget softgate against the single-budget (4096) softgate at the same step, per eval
budget 2048 / 4096 / 8192 (dev 256 questions x 4, gate q 0.2857). Paired bootstrap 95% over questions (10k draws).
  python experiments/ouro_mixed_dev_compare.py -> results/ouro-paper/r11-mixed-dev.csv
"""
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

P = "/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro"
STEPS = [100, 125, 150, 175, 200]
BUDGETS = [2048, 4096, 8192]


def single(b, s):
    return f"{P}/rl-4096/dev/softgate-step-{s}/gate" if b == 4096 else f"{P}/rl-4096/dev-b{b}/softgate-step-{s}/gate"


def load(d):
    q, tok = defaultdict(list), []
    for f in glob.glob(d + "/eval-*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            q[r["key"].split("/")[0]].append(r["correct"])
            tok.append(r["tokens"])
    if sum(map(len, q.values())) != 1024:
        return None
    return {k: np.mean(v) for k, v in q.items()}, float(np.mean(tok))


def main():
    rng = np.random.default_rng(0)
    rows = []
    for s in STEPS:
        for b in BUDGETS:
            m, r = load(f"{P}/rl-mixed/dev/step-{s}/b{b}/gate"), load(single(b, s))
            if m is None or r is None:
                continue
            keys = sorted(m[0])
            d = np.array([m[0][k] - r[0][k] for k in keys])
            lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]) * 100
            rows.append([s, b, round(100 * np.mean(list(m[0].values())), 1), round(m[1]),
                         round(100 * np.mean(list(r[0].values())), 1), round(r[1]), round(100 * d.mean(), 1),
                         round(lo, 1), round(hi, 1), "significant" if lo > 0 or hi < 0 else "no significant difference"])
    out = Path("results/ouro-paper/r11-mixed-dev.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "eval_budget", "mixed_acc", "mixed_tokens", "single4096_acc", "single4096_tokens", "diff",
                    "ci_lo", "ci_hi", "verdict"])
        w.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    main()
