"""Score the stage-0 runs of ouro_vllm.py: accuracy by loops and reasoning tokens for each benchmark,
and the pass-rate spread of the candidate training questions.

    python -m experiments.ouro_stage0_report --work checkpoints/ouro-stage0 --json results/.../stage0.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.ouro_depth_length_report import interval, mean, read, same

ENDS = {0, 2, 4}
SETS = {"competition": ["aime-2024", "aime-2025", "amc-2023"], "broad": ["math-500", "olympiad"], "pool": ["dapo", "deepscaler"]}


def scores(folder, targets, cuts, memo):
    """{question: {cut: [right per sample]}}, plus {question: [trace lengths]}."""
    answers, rows, lengths = read(folder / "answer.jsonl"), defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for key, trace in read(folder / "think.jsonl").items():
        q, tokens = key.split("/")[0], trace["tokens"]
        body = len(tokens) - (bool(tokens) and tokens[-1] in ENDS)
        lengths[q].append(body)
        for c in cuts:
            answer = answers[f"{key}/{min(c, body)}"]["answer"]
            pair = answer, targets[q]
            if pair not in memo:
                memo[pair] = same(*pair)
            rows[q][c].append(memo[pair])
    return rows, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("checkpoints/ouro-stage0"))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    memo, out = {}, {}
    runs = {"competition": ("comp", [1024, 2048, 4096, 8192]), "broad": ("broad", [1024, 2048, 4096, 8192]),
            "pool": ("pool", [1024, 2048, 4096])}
    for name, (short, cuts) in runs.items():
        targets = {q["id"]: q["target"] for q in json.loads((args.work / f"{name}.json").read_text())}
        got = {}
        for depth in (2, 3, 4):
            folder = args.work / "eval" / f"{short}-d{depth}"
            if (folder / "answer.jsonl").exists():
                got[depth] = scores(folder, targets, cuts, memo)
        print(f"\n===== {name}")
        for part in SETS[name] + ["all"]:
            qs = [q for q in targets if part == "all" or q.rsplit("-", 1)[0] == part]
            print(f"-- {part} ({len(qs)} questions); accuracy at reasoning tokens " + " / ".join(map(str, cuts)))
            for depth, (rows, lengths) in got.items():
                acc = [mean(mean(rows[q][c]) for q in qs) for c in cuts]
                stopped = mean(mean(n < cuts[-1] for n in lengths[q]) for q in qs)
                length = mean(mean(lengths[q]) for q in qs)
                out[f"{name}/{part}/d{depth}"] = {"accuracy": dict(zip(cuts, acc)), "finished": stopped, "tokens": length}
                text = " / ".join(f"{100 * a:5.1f}" for a in acc)
                print(f"   {depth} loops: {text}   finished by {cuts[-1]}: {100 * stopped:.0f}%, mean length {length:.0f}")
            # same compute: loops x tokens
            for budget in (4096, 8192, 16384):
                cells = [(d, budget // d) for d in got if budget // d in cuts or budget // d <= cuts[-1]]
                line = []
                for d, t in cells:
                    c = max(x for x in cuts if x <= t) if t not in cuts else t
                    if c * d != budget:
                        continue
                    rows = got[d][0]
                    line.append(f"{d}x{c}: {100 * mean(mean(rows[q][c]) for q in qs):.1f}")
                if len(line) > 1:
                    print(f"   compute {budget}: " + ", ".join(line))
            if 2 in got and 3 in got:
                for c in cuts:
                    a, b = got[2][0], got[3][0]
                    diff = [mean(b[q][c]) - mean(a[q][c]) for q in qs]
                    out[f"{name}/{part}/3 minus 2/{c}"] = [mean(diff), *interval(diff)]
        if name == "competition":
            for depth, (rows, _) in got.items():
                for c in cuts:
                    passk = mean(float(any(rows[q][c])) for q in targets)
                    out[f"{name}/pass@8/d{depth}/{c}"] = passk
                print(f"   pass@8, {depth} loops: " + " / ".join(f"{100 * out[f'{name}/pass@8/d{depth}/{c}']:.1f}" for c in cuts))
        if name == "pool":
            rows = got[2][0]
            for c in cuts:
                for part in SETS[name] + ["all"]:
                    qs = [q for q in targets if part == "all" or q.rsplit("-", 1)[0] == part]
                    spread = Counter(sum(rows[q][c]) for q in qs)
                    out[f"pool/{part}/{c}/right of 4"] = {k: spread[k] for k in range(5)}
                    useful = sum(spread[k] for k in (1, 2, 3)) / len(qs)
                    print(f"   pool {part:10s} at {c}: right of 4 = " + " ".join(f"{k}:{spread[k]}" for k in range(5))
                          + f"   some but not all right: {100 * useful:.0f}%")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
