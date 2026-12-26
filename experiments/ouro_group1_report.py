# Group-1 accuracy at budget 16384 across checkpoints. Group 1 = the 280 test questions where original + exit gate never
# finished in any sample (results/ouro-16k/group1-*.json). Every run is scored on the same questions and the same samples.
# Usage: python experiments/ouro_group1_report.py > results/ouro-16k/group1-trend.txt
import collections
import glob
import json
import re

R = "/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro"
ids = set()
for part in ("competition", "broad"):
    ids |= {q["id"] for q in json.load(open(f"results/ouro-16k/group1-{part}.json"))}


def bench(i):
    return re.sub(r"-\d+$", "", i)


def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            if r["key"].split("/")[0] in ids:
                out[r["key"]] = r
    return out


runs = {
    "original + gate": f"{R}/test-16k/base/*/gate/*.jsonl",
    "4096 softgate (16k step 0)": f"{R}/test-16k/sg4096/*/gate/*.jsonl",
    "warm step 75": f"{R}/test-16k/sgwarm75/*/gate/*.jsonl",
    "warm step 100": f"{R}/test-16k/sgwarm100/*/gate/*.jsonl",
    "warm step 150": f"{R}/test-16k-group1/sgwarm150/*/gate/*.jsonl",
    "from original step 75": f"{R}/test-16k-group1/sgbase75/*/gate/*.jsonl",
}
data = {k: load(v) for k, v in runs.items()}


def table(title, keep):
    # Score on the samples every complete run has; a run still missing part of group 1 is shown only if it covers them
    full = [v for v in data.values() if len(v) == max(map(len, data.values()))]
    common = {k for k in set.intersection(*map(set, full)) if keep(k)}
    benches = sorted({bench(k.split("/")[0]) for k in common})
    print(f"== {title}: {len(common)} samples, {len({k.split('/')[0] for k in common})} questions "
          "(accuracy = mean over questions)")
    print(" | ".join(["run", "all"] + benches + ["finished", "tokens", "loops"]))
    for name, v in data.items():
        if not v or not common <= set(v):
            print(f"{name} | (incomplete: {len(v)} samples)")
            continue
        per = collections.defaultdict(list)
        for k in common:
            per[k.split("/")[0]].append(v[k]["correct"])
        acc = {q: sum(x) / len(x) for q, x in per.items()}
        by = [100 * sum(a for q, a in acc.items() if bench(q) == b) / sum(bench(q) == b for q in acc) for b in benches]
        n = len(common)
        print(name, f"{100 * sum(acc.values()) / len(acc):.1f}", *[f"{x:.1f}" for x in by],
              f"{100 * sum(v[k]['natural'] for k in common) / n:.0f}%",
              f"{sum(v[k]['tokens'] for k in common) / n:.0f}", f"{sum(v[k]['loops'] for k in common) / n:.0f}", sep=" | ")
    print()


table("all of group 1", lambda k: True)
table("MATH-500 + OlympiadBench part of group 1", lambda k: not k.startswith(("aime", "amc")))
