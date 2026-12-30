#!/usr/bin/env python
"""Export the data behind the three Introduction findings as small CSV files for plotting and writing
(results/ouro-paper/findings-data/, described in its README.md). CPU only, no cluster files needed: reads
results/ouro-paper/{motivation-rows,checks,task-depth}.json and results/ouro-paper/f1-unbounded/*.jsonl
(F1-b/F1-c eval records copied from $P/ouro/unbounded). Run from the repo root."""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.ouro_task_depth import BENCHES, BUDGETS, CUTS, NAMES, bench, per_question  # noqa: E402

SRC = Path("results/ouro-paper")
OUT = SRC / "findings-data"
MODELS = {"ouro14-d2": "Ouro fixed 2", "ouro14-d3": "Ouro fixed 3", "ouro14-d4": "Ouro fixed 4",
          "qwen3-1.7b": "Qwen3-1.7B"}
r1 = lambda x: None if x is None else round(x, 1)


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def mean5(values):
    """5-benchmark mean of per-benchmark values (dict benchmark -> value)."""
    return sum(values[b] for b in BENCHES) / len(BENCHES)


def best_label(acc, d32, d43):
    """Best fixed depth; an adjacent depth whose paired 95% interval against the best crosses 0 counts as tied."""
    best = max(acc, key=lambda d: acc[d])
    tied = {best}
    if best == 2 and d32[2] >= 0:
        tied.add(3)
    if best == 3:
        if d32[1] <= 0:
            tied.add(2)
        if d43[2] >= 0:
            tied.add(4)
    if best == 4 and d43[1] <= 0:
        tied.add(3)
    return "=".join(str(d) for d in sorted(tied))


def boot_diff_of_diffs(a, b, draws=2000):
    """(mean of a) - (mean of b) for two independent sets of per-question values, bootstrap 95% interval."""
    rng = random.Random(0)
    a, b = list(a), list(b)
    m = lambda x: sum(x) / len(x)
    sims = sorted(m([rng.choice(a) for _ in a]) - m([rng.choice(b) for _ in b]) for _ in range(draws))
    return [100 * (m(a) - m(b)), 100 * sims[int(.025 * draws)], 100 * sims[int(.975 * draws)]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((SRC / "motivation-rows.json").read_text())
    checks = json.loads((SRC / "checks.json").read_text())
    task = json.loads((SRC / "task-depth.json").read_text())

    # ---------- Finding 1 ----------
    out = []
    for budget, key in ((4096, "gate 4096"), (16384, "gate 16k")):
        per = {}
        for b in BENCHES:
            g = task[key][b]
            s4, s3 = g["4-loop %"], g["deeper %"] - g["4-loop %"]
            per[b] = (100 - g["deeper %"], s3, s4, 2 + g["deeper %"] / 100 + g["4-loop %"] / 100, g["tokens"])
            out.append([budget, NAMES[b], *(round(x, 2) for x in per[b][:4]), round(per[b][4])])
        out.append([budget, "5-benchmark mean", *(round(mean5({b: per[b][i] for b in BENCHES}), 2) for i in range(4)),
                    round(mean5({b: per[b][4] for b in BENCHES}))])
    write("f1a_gate_depth_distribution.csv",
          ["budget_serial_loops", "benchmark", "pct_tokens_2_loops", "pct_tokens_3_loops", "pct_tokens_4_loops",
           "mean_loops_per_token", "mean_reasoning_tokens"], out)

    # F1-b / F1-c: no budget, reasoning cut at 16,384 tokens, AIME24+25 only (user 2026-12-30: MATH-500 dropped).
    # Fixed depth from the motivation traces at the 16,384 cut (16 samples per question); exit gate and random
    # deepening from their own runs (4 samples per question). Paired over questions.
    ci = CUTS.index(16384)
    aime = ("aime-2024", "aime-2025")
    acc, info = {}, {}
    for m in ("ouro14-d2", "ouro14-d3", "ouro14-d4"):
        mine = [r for r in rows[m] if bench(r["key"]) in aime]
        q = defaultdict(list)
        for r in mine:
            q[r["key"].split("/")[0]].append(r["right"][ci])
        d = int(m[-1])
        acc[MODELS[m]] = {k: sum(v) / len(v) for k, v in q.items()}
        lens = {b: [min(r["length"], 16384) for r in mine if bench(r["key"]) == b] for b in aime}
        info[MODELS[m]] = {b: (len(lens[b]), d, 100.0 * (d >= 3), sum(lens[b]) / len(lens[b]), None) for b in aime}
    runs = {"Ouro + exit gate (F1-b)": "gate", "Ouro random deepening, same mean depth (F1-c)": "rand"}
    for label, g in runs.items():
        mine = [json.loads(line) for line in (SRC / "f1-unbounded" / f"{g}-aime.jsonl").open()]
        q = defaultdict(list)
        for r in mine:
            q[r["key"].split("/")[0]].append(r["correct"])
        acc[label] = {k: sum(v) / len(v) for k, v in q.items()}
        info[label] = {}
        for b in aime:
            rb = [r for r in mine if bench(r["key"]) == b]
            tok = sum(r["tokens"] for r in rb)
            info[label][b] = (len(rb), sum(r["loops"] for r in rb) / tok,
                              100 * sum(sum(r["depth counts"][1:]) for r in rb) / tok, tok / len(rb),
                              100 * sum(r["natural"] for r in rb) / len(rb))
    by = {b: sorted(k for k in acc["Ouro + exit gate (F1-b)"] if k.startswith(b)) for b in aime}
    out = []
    for label in acc:
        per = {}
        for b in aime:
            n, lpt, deep, length, fin = info[label][b]
            a = 100 * sum(acc[label][k] for k in by[b]) / len(by[b])
            per[b] = (a, lpt, deep, length)
            out.append([NAMES[b], label, len(by[b]), n, r1(a), round(lpt, 3), r1(deep), round(length), round(length * lpt),
                        r1(fin) if fin is not None else ""])
        mean = [sum(per[b][i] for b in aime) / 2 for i in range(4)]
        out.append(["AIME24+25 mean", label, 60, sum(info[label][b][0] for b in aime), r1(mean[0]), round(mean[1], 3),
                    r1(mean[2]), round(mean[3]), round(mean[3] * mean[1]), ""])
    write("f1b_no_budget_16k_tokens.csv",
          ["benchmark", "method", "questions", "traces", "accuracy", "loops_per_token", "pct_tokens_3plus_loops",
           "mean_reasoning_tokens", "mean_serial_loops", "pct_finished_thinking"], out)
    rng = random.Random(0)
    draws = [{b: [rng.randrange(len(by[b])) for _ in by[b]] for b in aime} for _ in range(10000)]
    out = []
    for x, y in (("Ouro + exit gate (F1-b)", "Ouro fixed 4"), ("Ouro + exit gate (F1-b)", "Ouro fixed 3"),
                 ("Ouro + exit gate (F1-b)", "Ouro fixed 2"),
                 ("Ouro random deepening, same mean depth (F1-c)", "Ouro + exit gate (F1-b)"),
                 ("Ouro random deepening, same mean depth (F1-c)", "Ouro fixed 4"),
                 ("Ouro random deepening, same mean depth (F1-c)", "Ouro fixed 2")):
        diff = {b: [acc[x][k] - acc[y][k] for k in by[b]] for b in aime}
        mean = lambda d, b, idx: sum(diff[b][i] for i in idx) / len(idx)
        cells = [(NAMES[b], (b,)) for b in aime] + [("AIME24+25 mean", aime)]
        for name, members in cells:
            pt = 100 * sum(mean(None, b, range(len(diff[b]))) for b in members) / len(members)
            sims = sorted(100 * sum(mean(None, b, d[b]) for b in members) / len(members) for d in draws)
            lo, hi = sims[250], sims[9749]
            out.append([name, x, y, r1(pt), r1(lo), r1(hi), "no significant difference" if lo <= 0 <= hi else "significant"])
    write("f1b_paired_diffs.csv", ["benchmark", "method", "minus", "diff", "ci_lo", "ci_hi", "verdict"], out)

    # ---------- Finding 2 ----------
    acc_rows, early_rows, len_rows = [], [], []
    for m, label in MODELS.items():
        per_acc, per_early = defaultdict(dict), defaultdict(dict)
        for b in BENCHES:
            mine = [r for r in rows[m] if bench(r["key"]) == b]
            final = [r for r in mine if r["right"][-1]]
            for i, c in enumerate(CUTS):
                q = defaultdict(list)
                for r in mine:
                    q[r["key"].split("/")[0]].append(r["right"][i])
                per_acc[c][b] = 100 * sum(sum(v) / len(v) for v in q.values()) / len(q)
                per_early[c][b] = 100 * sum(r["right"][i] for r in final) / len(final)
                acc_rows.append([label, NAMES[b], c, r1(per_acc[c][b])])
                early_rows.append([label, NAMES[b], c, r1(per_early[c][b]), len(final)])
            len_rows.append([label, NAMES[b], len(mine), round(sum(r["length"] for r in mine) / len(mine)),
                             r1(100 * sum(r["finished"] for r in mine) / len(mine))])
        for c in CUTS:
            acc_rows.append([label, "5-benchmark mean", c, r1(mean5(per_acc[c]))])
            early_rows.append([label, "5-benchmark mean", c, r1(mean5(per_early[c])), ""])
    write("f2_accuracy_per_token_cut.csv", ["model", "benchmark", "token_cut", "accuracy"], acc_rows)
    write("f2_already_right_share.csv",
          ["model", "benchmark", "token_cut", "pct_of_finally_right_traces_already_right", "finally_right_traces"],
          early_rows)
    write("f2_unbounded_length.csv", ["model", "benchmark", "traces", "mean_reasoning_tokens",
                                      "pct_finished_within_32k"], len_rows)

    # ---------- Finding 3 ----------
    grid = checks["fixed depth at total loops B (cut B/d; non power-of-2 cuts interpolated)"]["5-benchmark mean"]
    out = []
    for budget, v in grid.items():
        for d in ("2", "3", "4"):
            a = v[d]
            if a == a:  # not NaN
                cut = int(budget) // int(d)
                out.append([int(budget), int(d), cut, a, int(cut & (cut - 1) != 0)])
    write("f3a_fixed_depth_vs_budget_5bench.csv",
          ["budget_serial_loops", "loops_per_token", "token_cut", "accuracy", "interpolated"], out)

    acc_rows, diff_rows = [], []
    for b in BENCHES:
        e = task["benchmarks"][b]
        for budget in BUDGETS:
            acc = {int(d): a for d, a in e["accuracy"][str(budget)].items()}
            d32, d43 = e["d3-d2"][str(budget)], e["d4-d3"][str(budget)]
            for d in (2, 3, 4):
                acc_rows.append([NAMES[b], budget, d, r1(acc[d]), int(d == 3 and (budget // 3) not in CUTS)])
            diff_rows.append([NAMES[b], budget, *map(r1, d32), *map(r1, d43), best_label(acc, d32, d43)])
    write("f3b_per_benchmark_accuracy.csv",
          ["benchmark", "budget_serial_loops", "loops_per_token", "accuracy", "interpolated"], acc_rows)
    write("f3b_per_benchmark_depth_gain.csv",
          ["benchmark", "budget_serial_loops", "d3_minus_d2", "d3_minus_d2_lo", "d3_minus_d2_hi", "d4_minus_d3",
           "d4_minus_d3_lo", "d4_minus_d3_hi", "best_depth_ties_by_ci"], diff_rows)
    write("f3b_per_benchmark_length.csv", ["benchmark", "questions", "mean_tokens_2_loops", "mean_tokens_3_loops",
                                           "mean_tokens_4_loops"],
          [[NAMES[b], task["benchmarks"][b]["questions"],
            *(round(task["benchmarks"][b]["mean length"][d]) for d in ("2", "3", "4"))] for b in BENCHES])

    # MATH-500 by difficulty level
    levels = json.loads((SRC / "math500-levels.json").read_text())
    group = lambda k: None if k not in levels else ("L1-2" if levels[k] <= 2 else f"L{levels[k]}")
    acc_rows, diff_rows = [], []
    gains = {}
    for g, e in task["math-500 levels"].items():
        for budget in BUDGETS[:-1]:
            acc = {int(d): a for d, a in e["accuracy"][str(budget)].items()}
            for d in (2, 3, 4):
                acc_rows.append([g, e["questions"], round(e["mean length d4"]), budget, d, r1(acc[d])])
            diff_rows.append([g, budget, *map(r1, e["d3-d2"][str(budget)]), *map(r1, e["d4-d3"][str(budget)])])
        mine = {d: [r for r in rows[f"ouro14-d{d}"] if group(r["key"].split("/")[0]) == g] for d in (2, 3)}
        gains[g] = {budget: (lambda q2, q3: [q3[k] - q2[k] for k in q2])(per_question(mine[2], 2, budget),
                                                                         per_question(mine[3], 3, budget))
                    for budget in BUDGETS[:-1]}
    write("f3c_math500_level_accuracy.csv",
          ["level", "questions", "mean_tokens_4_loops_no_budget", "budget_serial_loops", "loops_per_token", "accuracy"],
          acc_rows)
    write("f3c_math500_level_depth_gain.csv",
          ["level", "budget_serial_loops", "d3_minus_d2", "d3_minus_d2_lo", "d3_minus_d2_hi", "d4_minus_d3",
           "d4_minus_d3_lo", "d4_minus_d3_hi"], diff_rows)
    write("f3c_math500_L5_vs_L1-2.csv",
          ["budget_serial_loops", "gain_d3_minus_d2_L5_minus_L1-2", "lo", "hi"],
          [[budget, *map(r1, boot_diff_of_diffs(gains["L5"][budget], gains["L1-2"][budget]))]
           for budget in BUDGETS[:-1]])

    out = []
    for budget, key in ((4096, "gate 4096"), (16384, "gate 16k")):
        for b in BENCHES:
            g = task[key][b]
            out.append([budget, "benchmark", NAMES[b], round(g["tokens"]), r1(g["deeper %"]), r1(g["finished %"])])
        for lv, g in task[f"{key} by math-500 level"].items():
            out.append([budget, "MATH-500 level", lv, round(g["tokens"]), r1(g["deeper %"]), ""])
    write("f3d_gate_depth_by_task.csv",
          ["budget_serial_loops", "grouping", "group", "mean_reasoning_tokens", "pct_tokens_deepened",
           "pct_finished_within_budget"], out)

    write("f3_posthoc_vs_real_budget.csv",
          ["loops_per_token", "budget_serial_loops", "posthoc_cut_accuracy", "real_budget_run_accuracy"],
          [[2, 4096, 35.1, 36.0], [2, 16384, 47.3, 46.7], [3, 4096, 35.1, 34.3]])


if __name__ == "__main__":
    main()
