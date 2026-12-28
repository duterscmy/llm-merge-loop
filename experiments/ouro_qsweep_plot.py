#!/usr/bin/env python
"""Dev accuracy (DAPO dev, 256 questions x 4, budget 4096) against the exit-gate threshold q for the original model,
fixed-2 RL and softgate RL (step 175, trained with q = 0.2857). 95% intervals: bootstrap over questions.
Also the share of tokens that take a third or fourth loop. Output: results/ouro-paper/qsweep-dev.{png,json}."""

import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/ouro-rl-4096/qsweep")
QS = [0.1, 0.2, 0.2857, 0.4, 0.5]
MODELS = [("base", "Original + gate", "#257de0", "o"), ("r2", "Fixed-2 RL + gate", "#f47230", "s"),
          ("sg175", "Softgate RL", "#00b894", "^")]


def stats(path, draws=2000):
    per, deep, total = defaultdict(list), 0, 0
    for line in open(path):
        r = json.loads(line)
        per[r["key"].split("/")[0]].append(r["correct"])
        n2, n3, n4 = r["depth counts"]
        deep += n3 + n4
        total += n2 + n3 + n4
    q = [sum(v) / len(v) for v in per.values()]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(q) for _ in q) / len(q) for _ in range(draws))
    return {"acc": 100 * sum(q) / len(q), "lo": 100 * boot[int(.025 * draws)], "hi": 100 * boot[int(.975 * draws)],
            "deep %": 100 * deep / total, "questions": len(q)}


def main():
    out = {m: {str(q): stats(R / f"{m}-q{q}" / "eval-gate-4096-0.jsonl") for q in QS} for m, *_ in MODELS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
    for m, name, color, marker in MODELS:
        acc = [out[m][str(q)]["acc"] for q in QS]
        err = [[x - out[m][str(q)]["lo"] for q, x in zip(QS, acc)], [out[m][str(q)]["hi"] - x for q, x in zip(QS, acc)]]
        a.errorbar(QS, acc, yerr=err, color=color, marker=marker, ms=7, lw=2, capsize=3, label=name)
        b.plot(QS, [out[m][str(q)]["deep %"] for q in QS], color=color, marker=marker, ms=7, lw=2, label=name)
    for ax in (a, b):
        ax.axvline(0.2857, color="#999999", lw=1, ls="--", zorder=0)
        ax.set_xlabel("exit-gate threshold q")
        ax.set_xticks(QS)
        ax.set_xticklabels(["0.1", "0.2", "0.2857", "0.4", "0.5"])
        ax.grid(alpha=.25, lw=.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a.text(0.2857, a.get_ylim()[1], " default / softgate training q", color="#666666", fontsize=8, va="top")
    a.set_ylabel("dev accuracy (%), 95% CI")
    b.set_ylabel("tokens with 3+ loops (%)")
    a.legend(frameon=False, fontsize=8, loc="lower left")
    a.set_title("Accuracy vs threshold (budget 4096, dev)", fontsize=10)
    b.set_title("Share of deeper tokens", fontsize=10)
    fig.tight_layout()
    Path("results/ouro-paper").mkdir(exist_ok=True)
    fig.savefig("results/ouro-paper/qsweep-dev.png", dpi=160)
    Path("results/ouro-paper/qsweep-dev.json").write_text(json.dumps(out, indent=1) + "\n")
    for m, name, *_ in MODELS:
        print(name, " ".join(f"{q}:{out[m][str(q)]['acc']:.1f}[{out[m][str(q)]['lo']:.1f},{out[m][str(q)]['hi']:.1f}]"
                             f"/{out[m][str(q)]['deep %']:.0f}%" for q in QS))


if __name__ == "__main__":
    main()
