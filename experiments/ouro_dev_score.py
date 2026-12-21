"""Accuracy of ouro_vllm.py runs at their single cut, per question averaged over samples, with paired differences.

    python -m experiments.ouro_dev_score --questions dev.json --runs base=folder other=folder ...
The first run is the base of the differences.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.ouro_depth_length_report import interval, mean, read, same

ENDS = {0, 2, 4}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    targets = {q["id"]: q["target"] for q in json.loads(args.questions.read_text())}
    memo, base = {}, None
    for run in args.runs:
        name, folder = run.split("=")
        answers, right, length, done = read(Path(folder) / "answer.jsonl"), {}, {}, {}
        for key, trace in read(Path(folder) / "think.jsonl").items():
            q, tokens = key.split("/")[0], trace["tokens"]
            stopped = bool(tokens) and tokens[-1] in ENDS
            body = len(tokens) - stopped
            (answer,) = [a["answer"] for k, a in answers.items() if k.startswith(key + "/")]
            pair = answer, targets[q]
            if pair not in memo:
                memo[pair] = same(*pair)
            right.setdefault(q, []).append(memo[pair])
            length.setdefault(q, []).append(body)
            done.setdefault(q, []).append(stopped)
        per = {q: mean(v) for q, v in right.items()}
        text = (f"{name:12s} {100 * mean(per.values()):.1f}%  {mean(mean(v) for v in length.values()):.0f} tokens, "
                f"finished {100 * mean(mean(v) for v in done.values()):.0f}%")
        if base is None:
            base = per
        else:
            diff = [per[q] - base[q] for q in base]
            text += "   minus first: {:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in [mean(diff), *interval(diff)]))
        print(text)


if __name__ == "__main__":
    main()
