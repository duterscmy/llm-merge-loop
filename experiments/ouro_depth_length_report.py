#!/usr/bin/env python
"""Accuracy by loops per token, reasoning length and budget, and what choosing loops per question could give.

Usage: python experiments/ouro_depth_length_report.py <work> <name> [--json out.json]   (CPU)
"""

import argparse
import json
import random
import re
import signal
from collections import defaultdict
from pathlib import Path

import sympy

BUDGETS = (1024, 2048, 4096, 8192)
ALLOWED = re.compile(r"(sqrt|pi|[a-zA-Z]|\d+(\.\d+)?|[-+*/(),. ])*")


def plain(text):
    """LaTeX answer to a comparable string."""
    text = re.sub(r"\\(left|right|displaystyle|,|;|!|:| )", "", text.strip().rstrip("."))
    text = re.sub(r"\\(text|mathrm|textbf|mathbf|mbox)\{([^{}]*)\}", r"\2", text)
    text = text.replace("dfrac", "frac").replace("tfrac", "frac").replace("\\$", "").replace("$", "")
    text = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", text).replace("\\%", "").replace("%", "")
    text = re.sub(r"\^\{?\\circ\}?", "", text).replace("\\cdot", "*").replace("\\times", "*")
    text = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", text)
    text = re.sub(r"^[a-zA-Z]\s*(=|\\in)\s*", "", text)
    return re.sub(r"\s+", "", text)


def value(text):
    """Sympy value of a plain formula; None when it is anything else. Only whitelisted symbols are parsed."""
    text = text.replace("\\pi", "pi").replace("\\sqrt", "sqrt")
    text = re.sub(r"sqrt(\d)", r"sqrt(\1)", text)
    for _ in range(4):
        text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
        text = re.sub(r"sqrt\{([^{}]*)\}", r"sqrt(\1)", text)
        text = re.sub(r"\^\{?(-?\d)\}?(?!\d)", r"**\1", text)
    if len(text) > 80 or not ALLOWED.fullmatch(text) or re.search(r"[a-zA-Z]{2,}", re.sub("sqrt|pi", "", text)):
        return None
    text = re.sub(r"(\d|\))(?=[a-zA-Z(])", r"\1*", text)

    def late(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    signal.alarm(3)
    try:
        return sympy.sympify(text, locals={c: sympy.Symbol(c) for c in "abcdefghijklmnopqrstuvwxyzESINCOQ"})
    except Exception:
        return None
    finally:
        signal.alarm(0)


def same(answer, target):
    if answer is None:
        return False
    a, b = plain(answer), plain(target)
    if a == b:
        return True
    x, y = value(a), value(b)
    if x is None or y is None:
        return False
    try:
        return bool(sympy.simplify(x - y) == 0)
    except Exception:
        return False


def read(path):
    return {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}


def mean(values):
    values = list(values)
    return sum(values) / max(len(values), 1)


def interval(per_question, draws=4000):
    rng, n = random.Random(0), len(per_question)
    means = sorted(mean(rng.choices(per_question, k=n)) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("name")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--samples", type=int, default=0,
                        help="use only the first samples; needed when later ones are missing, as long traces finish last")
    parser.add_argument("--sample-ids", help="use only these samples, such as 0-5,8-17 (same purpose as --samples)")
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    args = parser.parse_args()
    wanted = {i for part in (args.sample_ids or "").split(",") if part
              for i in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}
    questions = {q["id"]: q for q in json.loads((args.work / "questions.json").read_text())}
    score, length, finished = {}, {}, {}  # [depth][budget][question] -> list over samples
    memo = {}
    for depth in (1, 2, 3, 4):
        think, answer = (args.work / f"{args.name}-{kind}-{depth}.jsonl" for kind in ("think", "answer"))
        if not think.exists() or not answer.exists():
            continue
        traces, answers = read(think), defaultdict(dict)
        for key, record in read(answer).items():
            trace, cut = key.rsplit("/", 1)
            answers[trace][int(cut)] = record["answer"]
        score[depth], length[depth] = ({b: defaultdict(list) for b in args.budgets} for _ in range(2))
        finished[depth] = {b: [] for b in args.budgets}
        for key in sorted(answers, key=lambda k: (k.split("/")[0], int(k.split("/")[1]))):
            name, full = key.split("/")[0], max(answers[key])
            number = int(key.split("/")[1])
            if args.samples and number >= args.samples or wanted and number not in wanted:
                continue
            done = traces[key]["finished"]
            for b in args.budgets:
                cut = min(b // depth, full)
                pair = answers[key].get(cut), questions[name]["target"]
                if pair not in memo:
                    memo[pair] = same(*pair)
                score[depth][b][name].append(memo[pair])
                length[depth][b][name].append(cut)
                finished[depth][b].append(done and cut == full)
    out = {"budgets": {}, "pairs": {}, "choice": {}}
    for group in ("all", "gsm8k", "math"):
        names = [q for q in questions if group == "all" or q.startswith(group)]
        print(f"\n== {group}: {len(names)} questions")
        for b in args.budgets:
            for depth in score:
                have = [q for q in names if score[depth][b][q]]
                per = [mean(score[depth][b][q]) for q in have]
                low, high = interval(per)
                used = mean(depth * mean(length[depth][b][q]) for q in have)
                print(f"budget {b:5d} loops, depth {depth}: accuracy {mean(per):.3f} [{low:.3f}, {high:.3f}], "
                      f"tokens {used / depth:6.0f}, loops used {used:6.0f}, n {len(have)}")
                out["budgets"][f"{group}/{b}/{depth}"] = {"accuracy": mean(per), "interval": [low, high],
                                                          "loops_used": used, "questions": len(have)}
        for b in args.budgets:  # the same questions at two depths
            for x, y in ((2, 4), (2, 3), (3, 4)):
                per = [mean(score[x][b][q]) - mean(score[y][b][q]) for q in names]
                low, high = interval(per)
                print(f"budget {b:5d}: depth {x} minus depth {y}: {mean(per):+.3f} [{low:+.3f}, {high:+.3f}]")
                out["pairs"][f"{group}/{b}/{x}-{y}"] = {"gain": mean(per), "interval": [low, high]}
        samples = min((len(v) for d in score for v in score[d][args.budgets[0]].values()), default=0)
        if samples < 4:
            continue
        for b in args.budgets:  # choose on one half of the samples, score on the other, both ways
            depths, gains, tops, agree = sorted(score, reverse=True), [], [], []
            half = samples // 2
            halves = (slice(0, half), slice(half, 2 * half)), (slice(half, 2 * half), slice(0, half))
            rows = [0.0] * len(names)
            for pick, test in halves:
                common = max(depths, key=lambda d: mean(mean(score[d][b][q][pick]) for q in names))
                for i, q in enumerate(names):
                    rank = lambda d: (mean(score[d][b][q][pick]), d == common)
                    best = max(depths, key=rank)
                    rows[i] += (mean(score[best][b][q][test]) - mean(score[common][b][q][test])) / 2
                tops.append(common)
            low, high = interval(rows)
            ceiling = mean(max(mean(score[d][b][q]) for d in depths) for q in names)
            print(f"budget {b:5d}: depth per question minus one depth {tops}: {mean(rows):+.3f} "
                  f"[{low:+.3f}, {high:+.3f}]   (in hindsight, inflated: {ceiling:.3f})")
            # the same with all other samples to choose from and one to score on
            single = [0.0] * len(names)
            for s in range(samples):
                rest = {d: [mean(v for j, v in enumerate(score[d][b][q]) if j != s) for q in names] for d in depths}
                common = max(depths, key=lambda d: mean(rest[d]))
                for i, q in enumerate(names):
                    best = max(depths, key=lambda d: (rest[d][i], d == common))
                    single[i] += (score[best][b][q][s] - score[common][b][q][s]) / samples
            one = interval(single)
            # spread of the true difference between two depths over questions, sampling noise removed
            spread = {}
            for x, y in ((2, 4), (2, 3), (3, 4)):
                per = [mean(score[x][b][q]) - mean(score[y][b][q]) for q in names]
                noise = mean(sum(mean(score[d][b][q]) * (1 - mean(score[d][b][q])) for d in (x, y)) / (samples - 1)
                             for q in names)
                total = sum((v - mean(per)) ** 2 for v in per) / (len(per) - 1)
                spread[f"{x}-{y}"] = [total, noise]
            print(f"    leaving one sample out: {mean(single):+.3f} [{one[0]:+.3f}, {one[1]:+.3f}]; variance of the "
                  "difference (seen, expected from noise): "
                  + ", ".join(f"{k} {v[0]:.3f} {v[1]:.3f}" for k, v in spread.items()))
            out["choice"][f"{group}/{b}"] = {"gain": mean(rows), "interval": [low, high], "common": tops,
                                             "leave_one_out": [mean(single), *one], "variance_seen_noise": spread}
    print("\nended by itself:", {d: {b: round(mean(v), 2) for b, v in finished[d].items()} for d in finished})
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
