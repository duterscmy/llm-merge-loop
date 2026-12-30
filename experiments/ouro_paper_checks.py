#!/usr/bin/env python
"""CPU-only checks for the paper plan (docs/ouro-budget/00_status_and_plan.md, appendix A.1). Recomputes from saved traces:

  1. motivation traces (no budget in the prompt, forced answer at cuts 512..32k): accuracy per cut, 5-benchmark mean
     and pooled; fixed depth d under a total-loop budget B read at the cut B/d (log-length interpolation between cuts);
  2. test runs with real budgets (ouro_depth_controller eval files): 5-benchmark accuracy, finish rate, tokens, loops,
     loops per token, and an estimate of loops with KV recomputation;
  3. paired bootstrap 95% intervals (questions resampled within each benchmark) for the 5-benchmark mean.

  apptainer exec --cleanenv -B /rds $SIF python -m experiments.ouro_paper_checks   (sympy is needed only to grade the
  motivation traces once; the graded rows are cached in results/ouro-paper/motivation-rows.json)
"""

from __future__ import annotations

import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path

R = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro")
OUT = Path("results/ouro-paper")
CUTS = [512, 1024, 2048, 4096, 8192, 16384, 32768]
BENCHES = ["aime-2024", "aime-2025", "amc-2023", "math-500", "olympiad"]


def bench(q):
    return next(b for b in BENCHES if q.startswith(b))


# ---------- motivation traces ----------

def motivation_rows():
    cache = OUT / "motivation-rows.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from experiments.ouro_depth_length_report import read, same
    targets = {q["id"]: q["target"] for f in ("competition", "broad")
               for q in json.loads(Path(f"results/ouro-controller/data/{f}.json").read_text())}
    out = {}
    for model in ("ouro14-d2", "ouro14-d3", "ouro14-d4", "qwen3-1.7b"):
        rows = []
        for folder in sorted((R / "motivation" / model).iterdir()):
            answers = read(folder / "answer.jsonl")
            cut_of = defaultdict(list)
            for k in answers:
                key, c = k.rsplit("/", 1)
                cut_of[key].append(int(c))
            for key, trace in read(folder / "think.jsonl").items():
                q, body = key.split("/")[0], max(cut_of[key])
                rows.append({"key": key, "length": body, "finished": len(trace["tokens"]) < CUTS[-1],
                             "right": [bool(same(answers[f"{key}/{min(c, body)}"]["answer"], targets[q]))
                                       for c in CUTS]})
        out[model] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def by_bench(values):
    """values: list of (question key, value) -> 5-benchmark mean of per-benchmark means, and the pooled mean."""
    per = defaultdict(list)
    for k, v in values:
        per[bench(k)].append(v)
    return sum(sum(x) / len(x) for x in per.values()) / len(per), sum(v for _, v in values) / len(values)


def curve(rows, pooled=False):
    return [by_bench([(r["key"], 100 * r["right"][i]) for r in rows])[pooled] for i in range(len(CUTS))]


def at(curve_, tokens):
    """Accuracy at a token cut, log-length interpolation between measured cuts."""
    if tokens >= CUTS[-1]:
        return curve_[-1]
    if tokens <= CUTS[0]:
        return float("nan") if tokens < CUTS[0] else curve_[0]
    i = max(j for j, c in enumerate(CUTS) if c <= tokens)
    if CUTS[i] == tokens:
        return curve_[i]
    w = (math.log(tokens) - math.log(CUTS[i])) / (math.log(CUTS[i + 1]) - math.log(CUTS[i]))
    return curve_[i] + w * (curve_[i + 1] - curve_[i])


# ---------- test runs ----------

def run(pattern):
    out = {}
    for f in glob.glob(str(R / pattern)):
        for line in open(f):
            r = json.loads(line)
            out[r["key"]] = r
    return out


def kv_loops(r):
    """Loops if a token computes only its own loops and missing deeper KV of earlier tokens is recomputed on demand:
    loop k must be run for every position up to the last token that reaches loop k. Positions of deep tokens are
    unknown (only depth counts are saved), so assume they are uniform: E[last of m among T] ~ T m / (m + 1)."""
    n2, n3, n4 = r["depth counts"]
    t = n2 + n3 + n4
    extra = sum(t * m / (m + 1) for m in (n3 + n4, n4))
    return 2 * t + extra


def summary(data):
    rows = list(data.items())
    s = {"traces": len(rows)}
    s["accuracy"], s["accuracy pooled"] = (100 * x for x in by_bench([(k, r["correct"]) for k, r in rows]))
    s["finished"], s["finished pooled"] = (100 * x for x in by_bench([(k, r["natural"]) for k, r in rows]))
    s["tokens"], s["tokens pooled"] = by_bench([(k, r["tokens"]) for k, r in rows])
    s["loops"], s["loops pooled"] = by_bench([(k, r["loops"]) for k, r in rows])
    s["loops per token"] = sum(r["loops"] for _, r in rows) / sum(r["tokens"] for _, r in rows)
    if all("depth counts" in r for _, r in rows):
        s["loops with KV recompute"], _ = by_bench([(k, kv_loops(r)) for k, r in rows])
    return s


def paired(a, b, draws=2000, seed=0):
    """5-benchmark mean of a minus b on shared samples; 95% interval resampling questions within each benchmark."""
    per = defaultdict(lambda: defaultdict(list))
    for k in set(a) & set(b):
        q = k.split("/")[0]
        per[bench(q)][q].append(a[k]["correct"] - b[k]["correct"])
    qs = {bn: [sum(v) / len(v) for v in d.values()] for bn, d in per.items()}
    point = 100 * sum(sum(v) / len(v) for v in qs.values()) / len(qs)
    rng, stats = random.Random(seed), []
    for _ in range(draws):
        stats.append(100 * sum(sum(rng.choice(v) for _ in v) / len(v) for v in qs.values()) / len(qs))
    stats.sort()
    return round(point, 1), round(stats[int(0.025 * draws)], 1), round(stats[int(0.975 * draws)], 1)


def main():
    report = {}
    mot = motivation_rows()
    cur = {m: curve(rows) for m, rows in mot.items()}
    cur_pooled = {m: curve(rows, pooled=True) for m, rows in mot.items()}
    report["motivation accuracy per cut, 5-benchmark mean"] = {m: dict(zip(CUTS, map(lambda x: round(x, 1), c)))
                                                               for m, c in cur.items()}
    report["motivation accuracy per cut, pooled"] = {m: dict(zip(CUTS, map(lambda x: round(x, 1), c)))
                                                     for m, c in cur_pooled.items()}
    iso = {}
    for name, cs in (("5-benchmark mean", cur), ("pooled", cur_pooled)):
        iso[name] = {B: {d: round(at(cs[f"ouro14-d{d}"], B / d), 1) for d in (2, 3, 4)}
                     for B in (1024, 2048, 4096, 8192, 16384, 32768, 65536)}
    report["fixed depth at total loops B (cut B/d; non power-of-2 cuts interpolated)"] = iso
    for m, rows in mot.items():
        length, _ = by_bench([(r["key"], r["length"]) for r in rows])
        good = [r for r in rows if r["right"][-1]]
        early = [(r["key"], 100 * any(r["right"][:3])) for r in good]
        first = [(r["key"], 100 * r["right"][2]) for r in good]
        report.setdefault("motivation lengths and early answers", {})[m] = {
            "mean length 5-benchmark": round(length), "mean length pooled": round(sum(r["length"] for r in rows) / len(rows)),
            "right at 32k: right at some cut <= 2048, pooled": round(sum(v for _, v in early) / len(early), 1),
            "right at 32k: right at some cut <= 2048, 5-benchmark": round(by_bench(early)[0], 1),
            "right at 32k: right at the 2048 cut itself, pooled": round(sum(v for _, v in first) / len(first), 1)}

    runs = {
        "4096 original fixed 2": "rl-4096/test/base/*/2/*.jsonl",
        "4096 original + gate": "rl-4096/test/base/*/gate/*.jsonl",
        "4096 fixed-2 RL": "rl-4096/test/fixed2-200/*/2/*.jsonl",
        "4096 fixed-2 RL + gate": "rl-4096/test/fixed2-200/*/gate/*.jsonl",
        "4096 fixed-2 RL + gate q0.2": "rl-4096/test/fixed2-200-q0.2/*/gate/*.jsonl",
        "4096 softgate + gate": "rl-4096/test/softgate-175/*/gate/*.jsonl",
        "16k original fixed 2": "test-16k/base/*/2/*.jsonl",
        "16k original + gate": "test-16k/base/*/gate/*.jsonl",
        "16k 4096 fixed-2 RL + gate": "test-16k/r2-4096/*/gate/*.jsonl",
        "16k 4096 softgate + gate": "test-16k/sg4096/*/gate/*.jsonl",
        "16k warm step 100 + gate": "test-16k/sgwarm100/*/gate/*.jsonl",
    }
    data = {k: run(v) for k, v in runs.items()}
    report["test runs"] = {k: {a: (round(b, 2) if isinstance(b, float) else b) for a, b in summary(v).items()}
                           for k, v in data.items() if v}
    pairs = [("4096 softgate + gate", "4096 original + gate"), ("4096 softgate + gate", "4096 fixed-2 RL + gate"),
             ("4096 softgate + gate", "4096 fixed-2 RL + gate q0.2"), ("4096 original + gate", "4096 original fixed 2"),
             ("16k warm step 100 + gate", "16k original + gate"), ("16k 4096 fixed-2 RL + gate", "16k original + gate"),
             ("16k warm step 100 + gate", "16k 4096 fixed-2 RL + gate")]
    report["paired differences, 5-benchmark mean [95%]"] = {f"{a} - {b}": paired(data[a], data[b])
                                                            for a, b in pairs if data[a] and data[b]}
    # gate vs fixed 4 at the same mean length (motivation curve, interpolated)
    m2 = {}
    for budget in ("4096", "16k"):
        s = report["test runs"][f"{budget} original + gate"]
        m2[budget] = {"gate accuracy": round(s["accuracy"], 1), "gate mean tokens (5-benchmark)": round(s["tokens"]),
                      "gate loops per token": round(s["loops per token"], 2),
                      **{f"fixed {d} at that token count": round(at(cur[f'ouro14-d{d}'], s["tokens"]), 1)
                         for d in (2, 3, 4)}}
    report["gate vs fixed depth at equal mean length (interpolated; M2 needs real cuts)"] = m2
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
