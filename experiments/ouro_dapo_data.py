#!/usr/bin/env python
"""Question files for training on DAPO-Math-17k and testing on AIME24/25, AMC23, MATH-500 and OlympiadBench.

  build   --parquet dapo_math_17k.parquet --tests competition.json broad.json --out results/ouro-dapo
  select  --questions results/ouro-dapo/train.json --runs RUN [RUN ...] --cut 2048 --out results/ouro-dapo
          (CPU) pass rate of every question over the traces of ouro_vllm.py sample (one folder per part, any number
          of samples), and the questions that are right in some but not all traces: mixed-<cut>.json.

Reads the verl-format parquet (17,398 rows, prompt wrapped in DAPO's "Solve ... Answer:" instructions), keeps the
bare problem text, and writes {"id": "dapo-<row>", "question", "target"} like the other question files, so the ids
match results/ouro-controller/data/pool.json.

Repairs: the parquet was written from strings whose backslash escapes were interpreted, so "\\frac" became a form
feed plus "rac" (691 rows). Form feed, vertical tab and backspace are turned back into \\f, \\v and \\b; rows with any
other control character (except newline and tab) are dropped.

Decontamination against the test questions, on lower-cased word tokens (letters and digits only):
  - a shared 13-gram that is not boilerplate, or
  - a difflib similarity of at least --similarity to a test question that shares at least one 8-gram.
An n-gram is boilerplate when it occurs in more than --common DAPO rows (phrases such as "where m and n are relatively
prime positive integers find m n").
Flagged rows are listed with their closest test question in decontamination.json and left out.

Split: the remaining rows are shuffled (seed 0); the first --dev rows are a development set for choosing steps during
training, the rest are the training pool. Files: train.json, dev.json, decontamination.json, summary.json.
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

HEAD = "Solve the following math problem step by step. The last line of your response should be of the form Answer: \\boxed{$Answer} where $Answer is the answer to the problem.\n\n"
TAIL = '\n\nRemember to put your answer on its own line after "Answer:".'
REPAIR = {"\x0c": "\\f", "\x0b": "\\v", "\x08": "\\b"}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def build(args):
    import pandas as pd

    table = pd.read_parquet(args.parquet)
    rows, dropped = [], []
    for number, record in enumerate(table.itertuples()):
        assert record.extra_info["index"] == number
        content = record.prompt[0]["content"]
        assert content.startswith(HEAD) and content.endswith(TAIL), number
        question = content[len(HEAD):-len(TAIL)]
        for bad, good in REPAIR.items():
            question = question.replace(bad, good)
        if any(ord(c) < 32 and c not in "\n\t" for c in question):
            dropped.append(number)
            continue
        rows.append({"id": f"dapo-{number}", "question": question.strip(), "target": record.reward_model["ground_truth"]})

    tests = [q for path in args.tests for q in json.loads(Path(path).read_text())]
    test_words = [words(q["question"]) for q in tests]
    row_words = [words(r["question"]) for r in rows]
    count13 = defaultdict(int)
    for tokens in row_words:
        for g in grams(tokens, 13):
            count13[g] += 1
    index13, index8 = defaultdict(set), defaultdict(set)
    for t, tokens in enumerate(test_words):
        for g in grams(tokens, 13):
            if count13[g] <= args.common:
                index13[g].add(t)
        for g in grams(tokens, 8):
            index8[g].add(t)

    clean, flagged = [], []
    for row, tokens in zip(rows, row_words):
        hits13 = set().union(*(index13.get(g, ()) for g in grams(tokens, 13)))
        near = set().union(*(index8.get(g, ()) for g in grams(tokens, 8)))
        joined = " ".join(tokens)
        best, score = None, 0.0
        for t in near | hits13:
            s = difflib.SequenceMatcher(None, joined, " ".join(test_words[t]), autojunk=False).ratio()
            if s > score:
                best, score = t, s
        if hits13 or score >= args.similarity:
            flagged.append({"id": row["id"], "test": tests[best]["id"], "similarity": round(score, 3),
                            "shared_13gram": bool(hits13), "question": row["question"][:300],
                            "test_question": tests[best]["question"][:300], "target": row["target"],
                            "test_target": tests[best]["target"]})
        else:
            clean.append(row)

    random.Random(0).shuffle(clean)
    dev, train = clean[:args.dev], clean[args.dev:]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.json").write_text(json.dumps(train, indent=1, ensure_ascii=False))
    (args.out / "dev.json").write_text(json.dumps(dev, indent=1, ensure_ascii=False))
    (args.out / "decontamination.json").write_text(json.dumps(flagged, indent=1, ensure_ascii=False))
    by_set = defaultdict(int)
    for f in flagged:
        by_set[f["test"].rsplit("-", 1)[0]] += 1
    summary = {"rows": len(table), "dropped_control_characters": dropped, "flagged": len(flagged),
               "flagged_by_test_set": dict(sorted(by_set.items())), "dev": len(dev), "train": len(train),
               "tests": {str(p): len(json.loads(Path(p).read_text())) for p in args.tests},
               "rules": {"ngram": 13, "boilerplate_above_rows": args.common, "similarity": args.similarity,
                         "candidate_ngram": 8}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def select(args):
    from experiments.ouro_stage0_report import scores

    targets = {q["id"]: q for q in json.loads(args.questions.read_text())}
    memo, right, lengths = {}, defaultdict(list), defaultdict(list)
    for folder in args.runs:
        rows, lens = scores(folder, {q: t["target"] for q, t in targets.items()}, [args.cut], memo)
        for q in rows:
            right[q] += rows[q][args.cut]
            lengths[q] += lens[q]
    counts = defaultdict(int)
    for q in right:
        counts[f"{sum(right[q])}/{len(right[q])}"] += 1
    mixed = [targets[q] | {"right": sum(right[q]), "tries": len(right[q])} for q in targets
             if q in right and 0 < sum(right[q]) < len(right[q])]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"passrate-{args.cut}.json").write_text(json.dumps(
        {q: {"right": right[q], "lengths": lengths[q]} for q in right}))
    (args.out / f"mixed-{args.cut}.json").write_text(json.dumps(mixed, indent=1, ensure_ascii=False))
    n = len(right)
    tries = len(next(iter(right.values()))) if right else 0
    finished = sum(l < args.cut for q in lengths for l in lengths[q]) / max(1, sum(map(len, lengths.values())))
    summary = {"questions": n, "of": len(targets), "cut": args.cut, "tries_first_question": tries,
               "mixed": len(mixed), "all_right": sum(all(r) for r in right.values()),
               "all_wrong": sum(not any(r) for r in right.values()),
               "mean_accuracy": sum(map(sum, right.values())) / max(1, sum(map(len, right.values()))),
               "finished_before_cut": finished, "counts": dict(sorted(counts.items()))}
    print(json.dumps(summary, indent=1))
    (args.out / f"select-{args.cut}.json").write_text(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "select"])
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--tests", type=Path, nargs="+")
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("--cut", type=int, default=2048)
    parser.add_argument("--similarity", type=float, default=0.7)
    parser.add_argument("--common", type=int, default=3)
    parser.add_argument("--dev", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"build": build, "select": select}[args.stage](args)


if __name__ == "__main__":
    main()
