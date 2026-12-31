"""R-7: where does RL help? Test questions are grouped by whether original + exit gate finishes thinking within the
budget, and the trained models are compared with it inside each group. CPU only, existing eval records.

To avoid regression to the mean, the samples of every question are split in half by sample index: one half (of the
original + gate run) picks the group, the other half (of every run) is scored. Competition questions have 16 samples
(8 / 8), MATH-500 and OlympiadBench 2 (1 / 1). Both directions are reported (even samples group / odd samples score,
and the reverse).
  group 1: original + gate finished none of its grouping samples
  group 2: finished some (only possible for competition questions)
  group 3: finished all
Accuracy in a group = mean over its questions of per-question accuracy on the scoring half. Paired bootstrap 95%
interval over questions, resampled within each benchmark (10k draws).
  python experiments/ouro_group_analysis.py -> results/ouro-paper/group-analysis.csv
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

O = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro")
RUNS = {
    4096: {"original + gate": O / "rl-4096/test/base", "fixed-2 RL + gate": O / "rl-4096/test/fixed2-200",
           "softgate": O / "rl-4096/test/softgate-175"},
    16384: {"original + gate": O / "test-16k/base", "fixed-2 RL (4096) + gate": O / "test-16k/r2-4096",
            "softgate (4096)": O / "test-16k/sg4096", "softgate (16k, warm step 100)": O / "test-16k/sgwarm100"},
}


def load(folder):
    rows = {}
    for f in folder.glob("*/gate/*.jsonl"):
        for line in f.open():
            r = json.loads(line)
            rows[r["key"]] = r
    assert len(rows) == 3762, (folder, len(rows))
    return rows


def bench(q):
    return re.sub(r"-\d+$", "", q)


def main():
    rng = np.random.default_rng(0)
    out = []
    for budget, runs in RUNS.items():
        data = {name: load(folder) for name, folder in runs.items()}
        base_name = next(iter(runs))
        base = data[base_name]
        questions = sorted({k.split("/")[0] for k in base})
        for direction, (pick, score) in {"even picks, odd scores": (0, 1), "odd picks, even scores": (1, 0)}.items():
            half = lambda k: int(k.split("/")[1]) % 2  # noqa: E731
            by_q = defaultdict(lambda: defaultdict(list))  # run -> question -> scoring rows
            fin = defaultdict(list)
            for k, r in base.items():
                if half(k) == pick:
                    fin[k.split("/")[0]].append(r["natural"])
            for name, rows in data.items():
                for k, r in rows.items():
                    if half(k) == score:
                        by_q[name][k.split("/")[0]].append((r["correct"], r["tokens"], r["natural"]))
            group = {q: 1 if not any(v) else 3 if all(v) else 2 for q, v in fin.items()}
            for g in (1, 2, 3):
                qs = [q for q in questions if group[q] == g]
                if not qs:
                    continue
                strata = defaultdict(list)
                for i, q in enumerate(qs):
                    strata[bench(q)].append(i)
                draws = [np.concatenate([rng.choice(ix, len(ix)) for ix in strata.values()]) for _ in range(10000)]
                draws = np.array(draws)
                stats = {n: np.array([np.mean(by_q[n][q], 0) for q in qs]) for n in data}
                counts = " ".join(f"{b}:{len(ix)}" for b, ix in sorted(strata.items()))
                names = list(data)
                pairs = [(n, base_name) for n in names[1:]] + [(names[2], names[1])]  # + softgate - fixed-2 RL
                for name, minus in pairs:
                    d = stats[name][:, 0] - stats[minus][:, 0]
                    lo, hi = np.percentile(100 * d[draws].mean(1), [2.5, 97.5])
                    out.append({
                        "budget": budget, "direction": direction, "group": g, "questions": len(qs),
                        "questions_per_benchmark": counts, "method": name, "minus": minus,
                        "acc_method": round(100 * stats[name][:, 0].mean(), 1),
                        "acc_minus": round(100 * stats[minus][:, 0].mean(), 1),
                        "diff": round(100 * d.mean(), 1), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1),
                        "verdict": "significant" if lo > 0 or hi < 0 else "no significant difference",
                        "tokens_method": round(stats[name][:, 1].mean()), "tokens_minus": round(stats[minus][:, 1].mean()),
                        "pct_finished_method": round(100 * stats[name][:, 2].mean(), 1),
                        "pct_finished_minus": round(100 * stats[minus][:, 2].mean(), 1),
                    })
    path = Path("results/ouro-paper/group-analysis.csv")
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r["budget"], r["direction"][:4], "g", r["group"], r["questions"], r["method"], "-", r["minus"][:8], r["acc_method"],
              r["acc_minus"], r["diff"], [r["ci_lo"], r["ci_hi"]], r["tokens_method"], r["tokens_minus"],
              r["pct_finished_method"], r["pct_finished_minus"])


if __name__ == "__main__":
    main()
