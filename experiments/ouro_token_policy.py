#!/usr/bin/env python
"""Does looping more only where the model hesitates pay off? Ouro-1.4B-Thinking, frozen.

Groups: every token 2 loops ("2"), every token 3 loops ("3"), or 2 loops and 4 where the entropy after loop 2
is above a threshold fixed on other questions ("mix"). Controls with the same share of deeper tokens (18.1%, as
measured for "mix"): a random choice ("rand") and the most confident tokens ("anti": entropy below its 0.181
quantile on the same older questions, 6.41e-6). All traces may reach the same number of tokens, so the
groups are compared at equal length (is the choice better?) and at equal loops (is it worth the compute?).
"mix" gets exact keys and values of all loops without paying for them, which favours it.

  prepare  (CPU) questions not used before, in two batches of equal size fixed in advance.
  check    "mix" with an unreachable threshold must act like 2 loops, with a negative one like 4 loops.
  run      traces, then answers after every cut.
  report   (CPU) accuracy per cut and paired differences.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

TOKENS, BUDGETS = (512, 1024), (1024, 2048)
BASE, DEEP, TEMPERATURE = 2, 4, 0.7
CHOSEN = {"mix": "high", "rand": "random", "anti": "low"}  # groups where tokens choose between BASE and DEEP


def costs(group, deeper, count):
    """Loops spent after each token."""
    total, out = 0, []
    for i in range(count):
        total += (DEEP if deeper[i] else BASE) if group in CHOSEN else int(group)
        out.append(total)
    return out


def cuts(group, deeper, count):
    """Reasoning tokens kept for every limit."""
    spent = costs(group, deeper, count)
    return {**{f"tokens {n}": min(n, count) for n in TOKENS},
            **{f"loops {b}": sum(c <= b for c in spent) for b in BUDGETS}}


def prepare(args):
    import pyarrow.parquet as pq

    from experiments.ouro_depth_length import boxed

    old = {q["question"] for q in json.loads(args.exclude.read_text())}
    rng, pools = random.Random(args.seed), {"gsm8k": [], "math": []}
    for i, row in enumerate(pq.read_table(next(args.data.glob("gsm8k/train-*.parquet"))).to_pylist()):
        if i >= 8:
            pools["gsm8k"].append({"id": f"gsm8k-{i}", "question": row["question"],
                                   "target": row["answer"].split("####")[1].strip().replace(",", "")})
    for path in sorted(args.data.glob("math/*/train-*.parquet")):
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            if boxed(row["solution"]):
                pools["math"].append({"id": f"math-{path.parent.name}-{i}", "question": row["problem"],
                                      "target": boxed(row["solution"]), "level": row["level"]})
    picked = {}
    for name, pool in pools.items():  # very long questions (mostly drawings) would cut the batch size
        keep = [q for q in pool if q["question"] not in old and len(q["question"]) <= 800]
        print(name, len(pool), "questions,", len(keep), "left")
        picked[name] = rng.sample(keep, 2 * args.questions)
    for batch in range(2):
        part = slice(batch * args.questions, (batch + 1) * args.questions)
        work = args.work / f"batch{batch + 1}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "questions.json").write_text(json.dumps(picked["gsm8k"][part] + picked["math"][part]))


def gpu(args):
    import torch
    from transformers import AutoTokenizer

    from experiments.ouro_depth_length import ANSWER, ASK, closed, read, serve
    from experiments.ouro_tta import load

    deadline = time.time() + 60 * args.minutes
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = load(args, torch.bfloat16)
    torch.manual_seed(args.seed)
    questions = json.loads((args.work / "questions.json").read_text())
    prompts = {q["id"]: tokenizer(tokenizer.apply_chat_template(
        [{"role": "user", "content": q["question"] + ASK + (f" Keep your thinking within {max(TOKENS)} tokens."
                                                            if args.say_budget else "")}], tokenize=False, add_generation_prompt=True,
        enable_thinking=True)).input_ids for q in questions}
    end = tokenizer.convert_tokens_to_ids("</think>")
    ends = {end, tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    stopped = lambda tokens: tokens[-1] in ends
    answered = lambda tokens: stopped(tokens) or closed(tokenizer.decode(tokens)) is not None

    if args.stage == "check":
        names = list(prompts)[::len(prompts) // 16][:16]

        def greedy(depth, rule):
            requests = [{"key": n, "ids": prompts[n], "limit": 200} for n in names]
            return {r["key"]: (t, r["deeper"]) for r, t, _ in
                    serve(model, requests, depth, 1024, 0.0, stopped, deadline, args.memory * 1e9, rule)}
        @torch.no_grad()
        def agree(traces):
            """Part of the tokens that are the top choice of one full pass, after BASE and after DEEP loops,
            and the lead of that top choice (in logits) where the token differs from it."""
            hits, total, leads = {BASE: 0, DEEP: 0}, 0, {BASE: [], DEEP: []}
            for n, (tokens, _) in traces.items():
                ids = torch.tensor([prompts[n] + tokens], device="cuda")
                place, state = torch.arange(ids.shape[1], device="cuda")[None], model.model.embed_tokens(ids)
                rotary, total = model.model.rotary_emb(state, place), total + len(tokens)
                for loop in range(DEEP):
                    for layer in model.model.layers:
                        state = layer(state, attention_mask=None, position_ids=place, past_key_value=None,
                                      use_cache=False, cache_position=None, position_embeddings=rotary, current_ut=loop)
                    state = model.model.norm(state)
                    if loop + 1 in hits:
                        logits = model.lm_head(state[0, len(prompts[n]) - 1:-1]).float()
                        new = ids[0, len(prompts[n]):]
                        hit = logits.argmax(-1) == new
                        hits[loop + 1] += hit.sum().item()
                        leads[loop + 1] += (logits.amax(-1) - logits.gather(1, new[:, None])[:, 0])[~hit].tolist()
            return {d: hits[d] / total for d in hits}, {d: max(leads[d], default=0.0) for d in leads}, total

        good = True
        for depth, threshold in ((BASE, 99.0), (DEEP, -1.0)):
            plain, again = greedy(depth, None), greedy(depth, None)
            mixed = greedy(DEEP, (BASE, threshold, TEMPERATURE))
            same = lambda a, b: sum(a[n][0] == b[n][0] for n in names)
            print(f"{depth} loops: identical traces: plain twice {same(plain, again)}/{len(names)}, "
                  f"plain and mix {same(plain, mixed)}/{len(names)}", flush=True)
            for label, traces in (("plain", plain), ("mix", mixed)):
                part, lead, total = agree(traces)
                print(f"  {label}: top choice of a full pass with {BASE} loops {part[BASE]:.4f}, {DEEP} loops "
                      f"{part[DEEP]:.4f} of {total}; largest lead where they differ {lead}", flush=True)
                # right depth reproduced up to rounding, wrong depth clearly rejected
                good &= part[depth] >= 0.99 and part[BASE + DEEP - depth] < 0.97
            good &= all(set(mixed[n][1]) == {int(depth == DEEP)} for n in names)
        print("check passed" if good else "check FAILED", flush=True)
        raise SystemExit(not good)

    group, rule = args.group, (BASE, args.threshold, TEMPERATURE, CHOSEN[args.group]) if args.group in CHOSEN else None
    depth = DEEP if rule else int(group)
    path, out, longest = args.work / f"think-{group}.jsonl", args.work / f"answer-{group}.jsonl", max(TOKENS)
    traces, requests = read(path), []
    for sample in range(args.samples):
        for name, ids in prompts.items():
            old = traces.get(f"{name}/{sample}", {"tokens": [], "deeper": []})
            if not (old["tokens"] and stopped(old["tokens"])) and len(old["tokens"]) < longest:
                requests.append({"key": f"{name}/{sample}", "old": old, "ids": ids + old["tokens"],
                                 "limit": longest - len(old["tokens"])})
    if requests:
        with path.open("a") as file:
            for r, tokens, _ in serve(model, requests, depth, max(map(len, prompts.values())) + longest + 1,
                                      TEMPERATURE, stopped, deadline, args.memory * 1e9, rule):
                print(json.dumps({"key": r["key"], "tokens": r["old"]["tokens"] + tokens,
                                  "deeper": r["old"]["deeper"] + r["deeper"]}), file=file, flush=True)
    done, requests, missing = read(out), [], 0
    suffix = tokenizer(ANSWER, add_special_tokens=False).input_ids
    traces = read(path)
    for sample in range(args.samples):
        for name in prompts:
            key, trace = f"{name}/{sample}", traces.get(f"{name}/{sample}", {"tokens": []})
            body = trace["tokens"]
            if not body or not stopped(body) and len(body) < longest:
                missing += 1
                continue
            body = body[:-1] if stopped(body) else body
            for cut in sorted(set(cuts(group, trace["deeper"], len(body)).values())):
                if f"{key}/{cut}" not in done:
                    requests.append({"key": f"{key}/{cut}", "ids": prompts[name] + body[:cut] + suffix, "limit": 64})
    if requests:
        requests.sort(key=lambda r: -len(r["ids"]))
        with out.open("a") as file:
            for r, tokens, finished in serve(model, requests, depth, len(requests[0]["ids"]) + 65, 0.0, answered,
                                             deadline, args.memory * 1e9, rule):
                if finished:
                    print(json.dumps({"key": r["key"], "answer": closed(tokenizer.decode(tokens))}), file=file, flush=True)
                else:
                    missing += 1
    print("unfinished:", missing, flush=True)
    raise SystemExit(bool(missing))


def report(args):
    from experiments.ouro_depth_length_report import interval, mean, read, same

    questions, score, spent, length, ended, deep = {}, {}, {}, {}, {}, defaultdict(list)
    for work in args.batches:
        questions.update({q["id"]: q for q in json.loads((work / "questions.json").read_text())})
    limits = [f"tokens {n}" for n in TOKENS] + [f"loops {b}" for b in BUDGETS]
    for group in args.groups:
        score[group], spent[group], length[group] = ({c: defaultdict(list) for c in limits} for _ in range(3))
        ended[group] = []
        for work in args.batches:
            answers = read(work / f"answer-{group}.jsonl")
            for key, trace in read(work / f"think-{group}.jsonl").items():
                name, tokens = key.split("/")[0], trace["tokens"]
                body = len(tokens) - (trace["tokens"][-1] in args.ends)
                ended[group].append(body < len(tokens))
                deep[group] += trace["deeper"]
                total = costs(group, trace["deeper"], body)
                for limit, cut in cuts(group, trace["deeper"], body).items():
                    score[group][limit][name].append(same(answers[f"{key}/{cut}"]["answer"], questions[name]["target"]))
                    spent[group][limit][name].append(total[cut - 1] if cut else 0)
                    length[group][limit][name].append(cut)
        counts = {len(score[group][limits[0]][q]) for q in questions}
        assert len(counts) == 1 and 0 not in counts, (group, counts)
    out = {"questions": len(questions), "deeper": {g: mean(v) for g, v in deep.items() if v}, "ended": {g: mean(v) for g, v in ended.items()},
           "accuracy": {}, "differences": {}}
    print(json.dumps({k: v for k, v in out.items() if v != {}}))
    for part in ("all", "gsm8k", "math"):
        names = [q for q in questions if part == "all" or q.startswith(part)]
        print(f"\n== {part}: {len(names)} questions")
        for limit in limits:
            per = {g: [mean(score[g][limit][q]) for q in names] for g in args.groups}
            for g in args.groups:
                row = {"accuracy": mean(per[g]), "loops": mean(mean(spent[g][limit][q]) for q in names),
                       "tokens": mean(mean(length[g][limit][q]) for q in names)}
                out["accuracy"][f"{part}/{limit}/{g}"] = row
                print(f"{limit:12s} {g:>4s}: {100 * row['accuracy']:.1f}%  {row['tokens']:.0f} tokens, {row['loops']:.0f} loops")
            for a, b in (("mix", "2"), ("mix", "3"), ("3", "2"), ("rand", "2"), ("anti", "2"), ("mix", "rand"),
                         ("mix", "anti"), ("rand", "anti")):
                if a in per and b in per:
                    diff = [x - y for x, y in zip(per[a], per[b])]
                    low, high = interval(diff)
                    out["differences"][f"{part}/{limit}/{a}-{b}"] = [mean(diff), low, high]
                    print(f"{limit:12s} {a} minus {b}: {100 * mean(diff):+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "check", "run", "report"])
    parser.add_argument("--model")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--say-budget", action="store_true",
                        help="run: state the longest reasoning (1024 tokens) in the prompt, as ouro_budget_rl.py trains")
    parser.add_argument("--group", choices=["2", "3", "mix", "rand", "anti"])
    parser.add_argument("--threshold", type=float, default=0.638, help="0.8 quantile on the 128 older questions; "
                        "rand: the probability; anti: 6.41e-6")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory", type=float, default=70, help="GB for keys and values")
    parser.add_argument("--minutes", type=float, default=80)
    parser.add_argument("--data", type=Path, help="prepare: folder with gsm8k/ and math/")
    parser.add_argument("--exclude", type=Path, help="prepare: older questions.json")
    parser.add_argument("--questions", type=int, default=256, help="prepare: per data set and batch")
    parser.add_argument("--batches", type=Path, nargs="+", help="report: work folders")
    parser.add_argument("--groups", nargs="+", default=["2", "3", "mix"])
    parser.add_argument("--ends", type=int, nargs="+", help="report: ids of the tokens that end the reasoning")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "check": gpu, "run": gpu, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
