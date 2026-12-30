"""R-4: models trained at budget 4096 evaluated at budgets 2048 / 4096 / 8192 (full test, exit gate q 0.2857, budget in
the prompt). CPU only. Per benchmark accuracy (mean over questions of per-question accuracy), 5-benchmark mean, mean
reasoning tokens / serial loops / finish rate (5-benchmark mean of per-question means), and paired bootstrap 95%
intervals over questions (resampled within each benchmark). Cells whose eval files are incomplete are skipped.
  python experiments/ouro_budget_transfer.py [budget ...]   -> results/ouro-paper/budget-transfer.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096")
BENCH = ["aime-2024", "aime-2025", "amc-2023", "math-500", "olympiad"]
MODELS = {"base": "original + gate", "fixed2-200": "fixed-2 RL (4096) + gate", "softgate-175": "softgate (4096)"}
PAIRS = [("softgate-175", "base"), ("softgate-175", "fixed2-200"), ("fixed2-200", "base")]


def folder(budget, model):
    return R / "test" / model if budget == 4096 else R / "test-budgets" / f"b{budget}" / model


def load(budget, model):
    rows = {}
    for f in folder(budget, model).glob("*/gate/*.jsonl"):
        for line in f.open():
            r = json.loads(line)
            rows[r["key"]] = r
    if len(rows) != 3762:
        return None
    q = defaultdict(list)
    for k, r in rows.items():
        q[k.split("/")[0]].append((r["correct"], r["tokens"], r["loops"], r["natural"]))
    return {k: np.mean(v, 0) for k, v in q.items()}  # question -> (acc, tokens, loops, finished)


def main():
    budgets = [int(b) for b in sys.argv[1:]] or [2048, 4096, 8192]
    rng = np.random.default_rng(0)
    report = {}
    for b in budgets:
        data = {m: load(b, m) for m in MODELS}
        qs = {x: sorted(q for q in next(d for d in data.values() if d) if q.rsplit("-", 1)[0] == x) for x in BENCH}
        draws = {x: rng.integers(0, len(qs[x]), (10000, len(qs[x]))) for x in BENCH}
        out = {}
        for m, d in data.items():
            if d is None:
                out[MODELS[m]] = "incomplete"
                continue
            per = {x: np.mean([d[q] for q in qs[x]], 0) for x in BENCH}
            mean = np.mean(list(per.values()), 0)
            out[MODELS[m]] = {**{x: round(100 * per[x][0], 1) for x in BENCH}, "5-benchmark mean": round(100 * mean[0], 1),
                              "tokens": round(mean[1]), "serial loops": round(mean[2]),
                              "loops per token": round(mean[2] / mean[1], 3), "finished %": round(100 * mean[3], 1)}
        for x_, y_ in PAIRS:
            if data[x_] is None or data[y_] is None:
                continue
            diff = {x: np.array([data[x_][q][0] - data[y_][q][0] for q in qs[x]]) for x in BENCH}
            pt = 100 * np.mean([diff[x].mean() for x in BENCH])
            bs = 100 * np.mean([diff[x][draws[x]].mean(1) for x in BENCH], 0)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            per_b = {x: round(100 * diff[x].mean(), 1) for x in BENCH}
            out[f"{MODELS[x_]} - {MODELS[y_]}"] = {"diff": round(pt, 1), "ci": [round(lo, 1), round(hi, 1)],
                                                   "significant": bool(lo > 0 or hi < 0), "per benchmark": per_b}
        report[b] = out
    path = Path("results/ouro-paper/budget-transfer.json")
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({str(k): v for k, v in report.items()})
    path.write_text(json.dumps(old, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
