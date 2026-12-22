#!/usr/bin/env python
"""Per-benchmark table of ouro_depth_controller.py eval runs: AIME24, AIME25, AMC23, MATH-500, OlympiadBench.

  python -m experiments.ouro_bench_report --root DIR [--groups 2 3 rule gate] [--base 2] [--json out.json]

DIR holds one folder per question file (competition, broad) with one folder per group, each with eval-*.jsonl.
For every benchmark and group: accuracy (mean over questions of the per-question mean over samples), share of traces
cut by the budget, share of tokens that ran more than 2 loops, theoretical longest reasoning (budget / mean loops per
token), mean tokens, mean loops used, and the paired difference to --base with a 95% bootstrap interval over questions.
"Average" is the unweighted mean of the five benchmarks (its interval resamples questions within each benchmark).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from experiments.ouro_depth_length_report import interval, mean

BENCHES = [("aime-2024", "AIME24"), ("aime-2025", "AIME25"), ("amc-2023", "AMC23"), ("math-500", "MATH-500"),
           ("olympiad", "OlympiadBench")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", default=["2", "3", "rule", "gate"])
    parser.add_argument("--base", default="2")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rows = defaultdict(dict)  # group -> key -> record
    for path in sorted(args.root.glob("*/*/eval-*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows[path.parent.name][r["key"]] = r
    groups = [g for g in args.groups if g in rows]
    common = set.intersection(*(set(rows[g]) for g in groups))
    budget = next(iter(rows[groups[0]].values()))["budget"]
    out = {"budget": budget, "groups": groups, "benchmarks": {}}
    per_bench_scores = {}
    for prefix, name in BENCHES:
        keys = sorted(k for k in common if k.rsplit("-", 1)[0] == prefix or k.split("/")[0].rsplit("-", 1)[0] == prefix)
        if not keys:
            continue
        questions = sorted({k.split("/")[0] for k in keys})
        samples = len(keys) // len(questions)
        print(f"\n== {name}: {len(questions)} questions x {samples} samples, budget {budget}")
        print(f"{'group':>6s} {'acc':>6s} {'cut':>5s} {'deeper':>7s} {'longest':>8s} {'tokens':>7s} {'loops':>6s}   minus {args.base}")
        scores, table = {}, {}
        for g in groups:
            by = defaultdict(list)
            for k in keys:
                by[k.split("/")[0]].append(rows[g][k])
            scores[g] = [mean(r["correct"] for r in by[q]) for q in questions]
            recs = [rows[g][k] for k in keys]
            counts = [sum(r["depth counts"][i] for r in recs) for i in range(3)]
            per_token = (2 * counts[0] + 3 * counts[1] + 4 * counts[2]) / max(sum(counts), 1)
            table[g] = {"accuracy": mean(scores[g]), "cut": mean(not r["natural"] for r in recs),
                        "deeper share": (counts[1] + counts[2]) / max(sum(counts), 1),
                        "longest": budget / per_token, "tokens": mean(r["tokens"] for r in recs),
                        "loops": mean(r["loops"] for r in recs)}
        for g in groups:
            t = table[g]
            diff = ""
            if g != args.base and args.base in scores:
                d = [a - b for a, b in zip(scores[g], scores[args.base])]
                low, high = interval(d)
                t["minus base"] = [mean(d), low, high]
                diff = f"{100 * mean(d):+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"
            print(f"{g:>6s} {100 * t['accuracy']:6.1f} {100 * t['cut']:4.0f}% {100 * t['deeper share']:6.1f}% "
                  f"{t['longest']:8.0f} {t['tokens']:7.0f} {t['loops']:6.0f}   {diff}")
        out["benchmarks"][name] = table
        per_bench_scores[name] = scores
    # average over benchmarks, with an interval that resamples questions inside every benchmark
    names = list(per_bench_scores)
    print(f"\n== average of {len(names)} benchmarks")
    rng = random.Random(0)
    out["average"] = {}
    for g in groups:
        acc = mean(mean(per_bench_scores[n][g]) for n in names)
        line = f"{g:>6s} {100 * acc:6.1f}"
        entry = {"accuracy": acc}
        if g != args.base:
            diffs = {n: [a - b for a, b in zip(per_bench_scores[n][g], per_bench_scores[n][args.base])] for n in names}
            point = mean(mean(diffs[n]) for n in names)
            draws = sorted(mean(mean(rng.choices(diffs[n], k=len(diffs[n]))) for n in names) for _ in range(4000))
            entry["minus base"] = [point, draws[100], draws[3899]]
            line += f"   {100 * point:+.1f} [{100 * draws[100]:+.1f}, {100 * draws[3899]:+.1f}]"
        out["average"][g] = entry
        print(line)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
