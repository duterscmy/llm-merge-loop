#!/usr/bin/env python
"""Dev-set curve of budget-RL checkpoints against step 0, paired by question.

  python experiments/ouro_rl_dev_score.py --dev DIR --run softgate:gate --run fixed2:2

DIR holds step-0/<group>/eval-*.jsonl (original model) and <run>-step-<N>/<group>/eval-*.jsonl (ouro_depth_controller.py
eval). Per checkpoint: traces, accuracy, share cut by the budget, mean tokens, share of tokens deeper than 2 loops, and the
paired difference to step 0 with a 95% bootstrap interval over questions.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load(p):
    return [json.loads(l) for f in p.glob("eval-*.jsonl") for l in f.read_text().splitlines()]


def per_question(rows):
    q = defaultdict(list)
    for r in rows:
        q[r["key"].split("/")[0]].append(r["correct"])
    return {k: sum(v) / len(v) for k, v in q.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="RUN:GROUP")
    args = parser.parse_args()
    rng = random.Random(0)
    for spec in args.run:
        run, group = spec.split(":")
        base = per_question(load(args.dev / "step-0" / group))
        print(f"== {run} (eval {group}):  step  traces  acc  cut%  tokens deeper%  minus step 0 [95%]")
        steps = [("step-0", args.dev / "step-0" / group)] + sorted(
            ((p.name, p / group) for p in args.dev.glob(f"{run}-step-*")), key=lambda x: int(x[0].rsplit("-", 1)[1]))
        for name, p in steps:
            rows = load(p)
            if not rows:
                print(f"{name:>18s} missing")
                continue
            n = len(rows)
            tokens = sum(r["tokens"] for r in rows)
            deep = sum(sum(r["depth counts"][1:]) for r in rows)
            q = per_question(rows)
            d = [q[k] - base[k] for k in sorted(set(q) & set(base))]
            boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            print(f"{name:>18s} {n:6d} {100 * sum(r['correct'] for r in rows) / n:5.1f} "
                  f"{100 * sum(not r['natural'] for r in rows) / n:5.1f} {tokens / n:7.0f} {100 * deep / tokens:6.1f}   "
                  f"{100 * sum(d) / len(d):+5.1f} [{100 * boot[50]:+.1f}, {100 * boot[1949]:+.1f}]")


if __name__ == "__main__":
    main()
