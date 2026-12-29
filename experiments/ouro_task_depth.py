#!/usr/bin/env python
"""Task dependence of the depth/length trade-off (finding 3). Per benchmark:
- accuracy of fixed 2/3/4 loops at serial-loop budgets 2k-64k: motivation traces (no budget in the prompt) cut at
  budget/depth tokens, answer forced at the same depth; 3-loop cuts are interpolated in log tokens between grid points;
- paired bootstrap (over questions) of d3 - d2 and d4 - d3;
- unbounded mean length per depth;
- how the exit gate spends depth per benchmark in the real budget runs (original model, 4096 and 16k).
Preliminary until M1 (real cuts at budget/d, answers at depth 4). Output: results/ouro-paper/task-depth.{json,png}."""

import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/ouro-paper")
RDS = "/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro"
CUTS = [512, 1024, 2048, 4096, 8192, 16384, 32768]
BUDGETS = [2048, 4096, 8192, 16384, 32768, 65536]
BENCHES = ["math-500", "olympiad", "amc-2023", "aime-2024", "aime-2025"]
NAMES = {"math-500": "MATH-500", "olympiad": "OlympiadBench", "amc-2023": "AMC23", "aime-2024": "AIME24",
         "aime-2025": "AIME25"}


def bench(key):
    return next(b for b in BENCHES if key.startswith(b))


def right_at(row, cut):
    """Right at a token cut; log interpolation between grid cuts; None below the first cut."""
    if cut >= CUTS[-1]:
        return float(row["right"][-1])
    if cut < CUTS[0]:
        return None
    for i in range(len(CUTS) - 1):
        a, b = CUTS[i], CUTS[i + 1]
        if a <= cut <= b:
            w = math.log(cut / a) / math.log(b / a)
            return (1 - w) * row["right"][i] + w * row["right"][i + 1]


def per_question(rows, depth, budget):
    q = defaultdict(list)
    for r in rows:
        v = right_at(r, budget / depth)
        if v is None:
            return None
        q[r["key"].split("/")[0]].append(v)
    return {k: sum(v) / len(v) for k, v in q.items()}


def boot(x, y, draws=2000):
    keys = sorted(set(x) & set(y))
    diff = [x[k] - y[k] for k in keys]
    rng = random.Random(0)
    means = sorted(sum(rng.choice(diff) for _ in diff) / len(diff) for _ in range(draws))
    return [100 * sum(diff) / len(diff), 100 * means[int(.025 * draws)], 100 * means[int(.975 * draws)]]


def gate_usage(pattern):
    s = defaultdict(lambda: [0, 0, 0, 0, 0])
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            n2, n3, n4 = r["depth counts"]
            x = s[bench(r["key"])]
            x[0] += n2 + n3 + n4
            x[1] += n3 + n4
            x[2] += n4
            x[3] += 1
            x[4] += r["natural"]
    return {b: {"tokens": x[0] / x[3], "deeper %": 100 * x[1] / x[0], "4-loop %": 100 * x[2] / x[0],
                "finished %": 100 * x[4] / x[3]} for b, x in s.items()}


def main():
    rows = json.loads((OUT / "motivation-rows.json").read_text())
    result = {"note": "fixed depth: motivation traces cut at budget/depth, answer at the same depth, 3 loops "
                      "interpolated; preliminary until M1", "benchmarks": {}}
    for b in BENCHES:
        mine = {d: [r for r in rows[f"ouro14-d{d}"] if bench(r["key"]) == b] for d in (2, 3, 4)}
        entry = {"questions": len({r["key"].split("/")[0] for r in mine[2]}),
                 "mean length": {d: sum(r["length"] for r in mine[d]) / len(mine[d]) for d in (2, 3, 4)},
                 "accuracy": {}, "d3-d2": {}, "d4-d3": {}, "best": {}}
        for budget in BUDGETS:
            q = {d: per_question(mine[d], d, budget) for d in (2, 3, 4)}
            acc = {d: None if q[d] is None else 100 * sum(q[d].values()) / len(q[d]) for d in (2, 3, 4)}
            entry["accuracy"][budget] = acc
            entry["d3-d2"][budget] = boot(q[3], q[2]) if q[3] and q[2] else None
            entry["d4-d3"][budget] = boot(q[4], q[3]) if q[4] and q[3] else None
            entry["best"][budget] = max((d for d in acc if acc[d] is not None), key=lambda d: acc[d])
        result["benchmarks"][b] = entry
    result["gate 4096"] = gate_usage(f"{RDS}/rl-4096/test/base/*/gate/eval-*.jsonl") or \
        gate_usage("results/ouro-rl-4096/test/base/*/gate/eval-*.jsonl")
    result["gate 16k"] = gate_usage(f"{RDS}/test-16k/base/*/gate/eval-*.jsonl")
    # within MATH-500 by difficulty level (levels from HuggingFaceH4/MATH-500, matched by order: math500-levels.json)
    levels = json.loads((OUT / "math500-levels.json").read_text())
    group = lambda k: None if k not in levels else ("L1-2" if levels[k] <= 2 else f"L{levels[k]}")
    result["math-500 levels"] = {}
    for g in ("L1-2", "L3", "L4", "L5"):
        mine = {d: [r for r in rows[f"ouro14-d{d}"] if group(r["key"].split("/")[0]) == g] for d in (2, 3, 4)}
        e = {"questions": len({r["key"].split("/")[0] for r in mine[2]}),
             "mean length d4": sum(r["length"] for r in mine[4]) / len(mine[4]), "accuracy": {}, "d3-d2": {}, "d4-d3": {}}
        for budget in BUDGETS[:-1]:
            q = {d: per_question(mine[d], d, budget) for d in (2, 3, 4)}
            e["accuracy"][budget] = {d: 100 * sum(q[d].values()) / len(q[d]) for d in (2, 3, 4)}
            e["d3-d2"][budget], e["d4-d3"][budget] = boot(q[3], q[2]), boot(q[4], q[3])
        result["math-500 levels"][g] = e
    for name, pattern in (("4096", f"{RDS}/rl-4096/test/base/broad/gate/eval-*.jsonl"),
                          ("16k", f"{RDS}/test-16k/base/broad/gate/eval-*.jsonl")):
        s = defaultdict(lambda: [0, 0, 0])
        for f in glob.glob(pattern):
            for line in open(f):
                r = json.loads(line)
                g = group(r["key"].split("/")[0])
                if g:
                    n2, n3, n4 = r["depth counts"]
                    s[g][0] += n2 + n3 + n4
                    s[g][1] += n3 + n4
                    s[g][2] += 1
        result[f"gate {name} by math-500 level"] = {g: {"tokens": x[0] / x[2], "deeper %": 100 * x[1] / x[0]}
                                                    for g, x in sorted(s.items())}
    (OUT / "task-depth.json").write_text(json.dumps(result, indent=1) + "\n")

    for b in BENCHES:
        e = result["benchmarks"][b]
        print(f"\n{NAMES[b]} ({e['questions']} questions), unbounded length d2/d3/d4: "
              + " / ".join(f"{e['mean length'][d]:.0f}" for d in (2, 3, 4)))
        for budget in BUDGETS:
            a = e["accuracy"][budget]
            cells = [f"d{d} {a[d]:5.1f}" for d in (2, 3, 4)]
            sig = []
            for k in ("d3-d2", "d4-d3"):
                m, lo, hi = e[k][budget]
                sig.append(f"{k} {m:+5.1f} [{lo:+.1f}, {hi:+.1f}]{'*' if lo > 0 or hi < 0 else ''}")
            print(f"  {budget // 1024:>2}k  " + "  ".join(cells) + f"  best d{e['best'][budget]}  " + "  ".join(sig))
    for k in ("gate 4096", "gate 16k"):
        print(k, " | ".join(f"{NAMES[b]}: {v['tokens']:.0f} tok, deeper {v['deeper %']:.0f}%, finished {v['finished %']:.0f}%"
                            for b, v in sorted(result[k].items(), key=lambda kv: BENCHES.index(kv[0]))))

    colors = {2: "#257de0", 3: "#f47230", 4: "#00b894"}
    markers = {2: "o", 3: "s", 4: "^"}
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharex=True)
    for ax, b in zip(axes, BENCHES):
        e = result["benchmarks"][b]
        for d in (2, 3, 4):
            ax.plot(BUDGETS, [e["accuracy"][x][d] for x in BUDGETS], color=colors[d], marker=markers[d], ms=6, lw=2,
                    ls="--" if d == 3 else "-", label=f"{d} loops" + (" (interp.)" if d == 3 else ""))
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([f"{x // 1024}k" for x in BUDGETS])
        ax.set_title(f"{NAMES[b]} (len {e['mean length'][4] / 1000:.1f}k at 4 loops)", fontsize=9)
        ax.grid(alpha=.25, lw=.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("serial-loop budget")
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "task-depth.png", dpi=160)


if __name__ == "__main__":
    main()
