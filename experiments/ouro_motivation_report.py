#!/usr/bin/env python
"""Motivation analysis: do looped models get stuck, and how much reasoning is needed before the answer is there?

  python -m experiments.ouro_motivation_report --root DIR --models ouro14-d4 ouro14-d2 qwen3-1.7b [--json out.json]

DIR/<model>/<part>/{think,answer}.jsonl from ouro_vllm.py sample (no budget in the prompt, up to --longest tokens,
the boxed answer forced after every cut). Per model and benchmark:
  - accuracy at every cut (a trace shorter than the cut is answered at its end);
  - finished: the model closed its reasoning itself before the limit; capped: it hit the limit;
  - looping: capped and the last WINDOW tokens repeat themselves (share of distinct N-grams below --distinct);
  - for traces right at the end: the first cut at which the forced answer is already right, and the share of the
    reasoning written after it ("after first right": tokens after that cut / all tokens).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiments.ouro_stage0_report import read
from experiments.ouro_depth_length_report import same

BENCHES = [("aime-2024", "AIME24"), ("aime-2025", "AIME25"), ("amc-2023", "AMC23"), ("math-500", "MATH-500"),
           ("olympiad", "OlympiadBench")]
def bench(question):
    for prefix, name in BENCHES:
        if question.rsplit("-", 1)[0] == prefix or question.startswith(prefix):
            return name
    return "other"


def distinct(tokens, n):
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--questions", type=Path, nargs="+",
                        default=[Path("results/ouro-controller/data/competition.json"),
                                 Path("results/ouro-controller/data/broad.json")])
    parser.add_argument("--longest", type=int, default=32768)
    parser.add_argument("--window", type=int, default=4096)
    parser.add_argument("--ngram", type=int, default=20)
    parser.add_argument("--distinct", type=float, default=0.5)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    targets = {q["id"]: q["target"] for f in args.questions for q in json.loads(f.read_text())}
    out = {}
    memo = {}
    for model in args.models:
        rows = []  # one per trace
        for folder in sorted((args.root / model).iterdir()):
            if not (folder / "answer.jsonl").exists():
                continue
            answers = read(folder / "answer.jsonl")
            cut_of = defaultdict(list)
            for k in answers:
                trace_key, c = k.rsplit("/", 1)
                cut_of[trace_key].append(int(c))
            for key, trace in read(folder / "think.jsonl").items():
                q, tokens = key.split("/")[0], trace["tokens"]
                body = max(cut_of[key])  # the answer after the whole reasoning is asked at min(cut, body)
                ended = len(tokens) < args.longest
                right = {}
                for c in CUTS:
                    pair = answers[f"{key}/{min(c, body)}"]["answer"], targets[q]
                    if pair not in memo:
                        memo[pair] = same(*pair)
                    right[c] = memo[pair]
                tail = tokens[-args.window:]
                rows.append({"q": q, "bench": bench(q), "length": body, "finished": ended,
                             "looping": (not ended) and distinct(tail, args.ngram) < args.distinct,
                             "tail distinct": distinct(tail, args.ngram), "right": right})
        out[model] = summarize(model, rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n")


CUTS = [512, 1024, 2048, 4096, 8192, 16384, 32768]


def summarize(model, rows):
    print(f"\n==== {model}: {len(rows)} traces")
    names = [n for _, n in BENCHES if any(r["bench"] == n for r in rows)] + ["all"]
    head = "".join(f"{'@' + str(c):>7s}" for c in CUTS)
    print(f"{'bench':>14s} {'n':>5s} {'finish':>7s} {'capped':>7s} {'loop':>6s} {'len':>7s}{head}"
          f" {'right≤2k':>9s} {'after1st':>9s}")
    result = {}
    for name in names:
        rs = [r for r in rows if name == "all" or r["bench"] == name]
        n = len(rs)
        acc = {c: 100 * sum(r["right"].get(c, False) for r in rs) / n for c in CUTS}
        good = [r for r in rs if r["right"].get(CUTS[-1])]
        first = [min((c for c in CUTS if r["right"].get(c)), default=None) for r in good]
        early = 100 * sum(f is not None and f <= 2048 for f in first) / max(len(good), 1)
        after = [max(0, r["length"] - f) / max(r["length"], 1) for r, f in zip(good, first) if f is not None]
        line = {"traces": n, "finished": 100 * sum(r["finished"] for r in rs) / n,
                "capped": 100 * sum(not r["finished"] for r in rs) / n,
                "looping": 100 * sum(r["looping"] for r in rs) / n,
                "mean length": sum(r["length"] for r in rs) / n, "accuracy at cut": acc,
                "right at the end, already right by 2048": early,
                "share of reasoning after the first right cut": 100 * sum(after) / max(len(after), 1)}
        result[name] = line
        print(f"{name:>14s} {n:5d} {line['finished']:6.1f}% {line['capped']:6.1f}% {line['looping']:5.1f}% "
              f"{line['mean length']:7.0f}" + "".join(f"{acc[c]:7.1f}" for c in CUTS) +
              f" {early:8.1f}% {line['share of reasoning after the first right cut']:8.1f}%")
    return result


if __name__ == "__main__":
    main()
