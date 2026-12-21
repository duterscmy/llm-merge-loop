#!/usr/bin/env python
"""Teach Ouro-1.4B-Thinking to say after 1 or 2 loops what it says after 4, then spend the saved loops on length.

Question: at a fixed budget of loops per question (loops x reasoning tokens), does moving the last loops into the
weights beat the best setting of the original model?

  prepare  (CPU) questions for training and development, apart from every question evaluated so far.
  sample   write reasoning traces with a fixed number of loops; with --cuts also answer after every cut.
  train    KL from the frozen original after 4 loops to the student after --depths loops, on the reasoning tokens.
           No correct answers are used, so the student can only learn what the original already does.
  report   (CPU) accuracy of several systems at equal budgets and equal lengths, paired over questions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

TEMPERATURE = 0.7


def prepare(args):
    import pyarrow.parquet as pq

    from experiments.ouro_depth_length import boxed

    old = {q["question"] for path in args.exclude for q in json.loads(path.read_text())}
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
    parts = {"dev": [], "train": []}
    for name, pool in pools.items():
        keep = [q for q in pool if q["question"] not in old and len(q["question"]) <= 800]
        rng.shuffle(keep)
        parts["dev"] += keep[:args.dev]
        parts["train"] += keep[args.dev:]
        print(name, "left", len(keep))
    rng.shuffle(parts["train"])
    args.work.mkdir(parents=True, exist_ok=True)
    for part, questions in parts.items():
        (args.work / f"{part}.json").write_text(json.dumps(questions))
        print(part, len(questions))


def setup(args):
    import torch
    from transformers import AutoTokenizer

    from experiments.ouro_depth_length import ASK

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ends = {tokenizer.convert_tokens_to_ids(t) for t in ("</think>", "<|im_end|>", "<|endoftext|>")}

    def prompt(question, budget=None):
        """With a budget, the prompt also states how many reasoning tokens the model may write."""
        text = question + ASK + (f" Keep your thinking within {budget} tokens." if budget else "")
        return tokenizer(tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=True)).input_ids
    return torch, tokenizer, ends, prompt


def sample(args):
    from experiments.ouro_depth_length import ANSWER, closed, read, serve
    from experiments.ouro_tta import load

    torch, tokenizer, ends, prompt = setup(args)
    deadline = time.time() + 60 * args.minutes
    model = load(args, torch.bfloat16)
    torch.manual_seed(args.seed)
    first, last = args.part
    prompts = {q["id"]: prompt(q["question"], args.longest if args.say_budget else None) for q in json.loads(args.questions.read_text())[first:last or None]}
    stopped = lambda tokens: tokens[-1] in ends
    answered = lambda tokens: stopped(tokens) or closed(tokenizer.decode(tokens)) is not None
    args.out.mkdir(parents=True, exist_ok=True)
    path, out = args.out / "think.jsonl", args.out / "answer.jsonl"
    traces, requests = read(path), []
    complete = lambda tokens: bool(tokens) and (stopped(tokens) or len(tokens) >= args.longest)
    for number in range(args.samples):
        for name, ids in prompts.items():
            old = traces.get(f"{name}/{number}", {"tokens": []})["tokens"]
            if not complete(old):
                requests.append({"key": f"{name}/{number}", "old": old, "ids": ids + old, "limit": args.longest - len(old)})
    if requests:
        with path.open("a") as file:
            for r, tokens, _ in serve(model, requests, args.depth, max(map(len, prompts.values())) + args.longest + 1,
                                      TEMPERATURE, stopped, deadline, args.memory * 1e9):
                print(json.dumps({"key": r["key"], "tokens": r["old"] + tokens}), file=file, flush=True)
    missing, requests, done, traces = 0, [], read(out), read(path)
    suffix = tokenizer(ANSWER, add_special_tokens=False).input_ids
    for number in range(args.samples):
        for name in prompts:
            key = f"{name}/{number}"
            body = traces.get(key, {"tokens": []})["tokens"]
            if not complete(body):
                missing += 1
                continue
            body = body[:-1] if stopped(body) else body
            for cut in sorted({min(c, len(body)) for c in args.cuts}):
                if f"{key}/{cut}" not in done:
                    requests.append({"key": f"{key}/{cut}", "ids": prompts[name] + body[:cut] + suffix, "limit": 64})
    if requests:
        requests.sort(key=lambda r: -len(r["ids"]))
        with out.open("a") as file:
            for r, tokens, finished in serve(model, requests, args.depth, len(requests[0]["ids"]) + 65, 0.0, answered,
                                             deadline, args.memory * 1e9):
                if finished:
                    print(json.dumps({"key": r["key"], "answer": closed(tokenizer.decode(tokens)), "tokens": tokens}),
                          file=file, flush=True)
                else:
                    missing += 1
    print("unfinished:", missing, flush=True)
    raise SystemExit(bool(missing))


def select(args):
    """Per question, the shortest of the finished traces with a correct answer, for train --loss words; and for
    --loss pairs the same trace against a bad one: wrong or cut off, else the longest if it is 1.2 times as long."""
    from experiments.ouro_depth_length_report import mean, read, same

    questions = {q["id"]: q for path in args.questions_all for q in json.loads(path.read_text())}
    good, bad, tried, correct = defaultdict(list), defaultdict(list), set(), []
    for folder in args.traces:
        answers = read(folder / "answer.jsonl")
        for key, trace in read(folder / "think.jsonl").items():
            q, tokens = key.split("/")[0], trace["tokens"]
            tried.add(q)
            if tokens[-1] != 4:  # cut off, or ended without </think>
                correct.append(0)
                bad[q].append(tokens)
                continue
            correct.append(same(answers[f"{key}/{len(tokens) - 1}"]["answer"], questions[q]["target"]))
            if correct[-1]:
                good[q].append((len(tokens), key, tokens))
            else:
                bad[q].append(tokens)
    args.out.mkdir(parents=True, exist_ok=True)
    pick = random.Random(args.seed + 1)
    with (args.out / "think.jsonl").open("w") as file:
        for q, traces in good.items():  # --any: a correct trace at random, as a control for the length
            _, key, tokens = pick.choice(traces) if args.any else min(traces)
            print(json.dumps({"key": key, "tokens": tokens}), file=file)
    rng, kinds = random.Random(args.seed), defaultdict(int)
    with (args.out / "pairs.jsonl").open("w") as file:
        for q, traces in good.items():
            (short, key, chosen), (longest, _, other) = min(traces), max(traces)
            if bad[q]:
                kind, other = "wrong or cut", rng.choice(bad[q])
            elif longest >= 1.2 * short:
                kind = "longer"
            else:
                continue
            kinds[f"{q.split('-')[0]} {kind}"] += 1
            print(json.dumps({"key": key, "chosen": chosen, "rejected": other}), file=file)
    print("pairs:", dict(kinds))
    kept = [len(json.loads(line)["tokens"]) for line in (args.out / "think.jsonl").open()]
    print(f"tokens kept {mean(kept):.0f}", end="; ")
    print(f"{len(good)} of {len(tried)} questions ({sum(q.startswith('gsm') for q in good)} gsm8k); finished and correct: "
          f"{100 * mean(correct):.1f}% of traces; "
          f"average of the same questions {mean(mean(x[0] for x in t) for t in good.values()):.0f}")


def train(args):
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import save_file

    from experiments.ouro_depth_length import read
    from experiments.ouro_tta import load

    torch, tokenizer, ends, prompt = setup(args)
    questions = {q["id"]: q for path in args.questions_all for q in json.loads(path.read_text())}

    def examples(folders):
        out = []
        for folder in folders:
            for key, trace in sorted(read(folder / "think.jsonl").items()):
                ids = prompt(questions[key.split("/")[0]]["question"])
                out.append((ids, trace["tokens"], 1.0))
        return out

    def forced(folders):
        """Answers the original gave after its reasoning was cut: the student must also keep this ability."""
        from experiments.ouro_depth_length import ANSWER

        suffix, out = tokenizer(ANSWER, add_special_tokens=False).input_ids, []
        for folder in folders:
            traces = read(folder / "think.jsonl")
            for key, answer in sorted(read(folder / "answer.jsonl").items()):
                trace, cut = key.rsplit("/", 1)
                ids = prompt(questions[key.split("/")[0]]["question"])
                out.append((ids + traces[trace]["tokens"][:int(cut)] + suffix, answer["tokens"], args.answer_weight))
        return out

    teacher = load(args, torch.bfloat16)
    start = argparse.Namespace(**{**vars(args), "model": args.start or args.model})
    student = load(start, torch.float32)
    student.requires_grad_(True)
    student.lm_head.requires_grad_(False)
    student.model.embed_tokens.requires_grad_(False)
    weights = [p for n, p in student.named_parameters() if p.requires_grad and "early_exit_gate" not in n]
    print("trainable", sum(p.numel() for p in weights), flush=True)

    def states(model, ids, depths):
        place = torch.arange(ids.shape[1], device="cuda")[None]
        state = model.model.embed_tokens(ids)
        rotary, out = model.model.rotary_emb(state, place), {}
        for loop in range(max(depths)):
            for layer in model.model.layers:
                def run(x, layer=layer, loop=loop):
                    return layer(x, attention_mask=None, position_ids=place, past_key_value=None, use_cache=False,
                                 cache_position=None, position_embeddings=rotary, current_ut=loop)
                # With two or more loops the activations do not fit, so they are computed again going backward.
                state = checkpoint(run, state, use_reentrant=False) if state.requires_grad and max(depths) > 1 \
                    else run(state)
            state = model.model.norm(state)
            if loop + 1 in depths:
                out[loop + 1] = state
        return out

    def losses(batch, depths, words=False):
        """Weighted sum over new tokens of KL(original after 4 loops, student after d loops); matching top choices;
        sum of weights.
        With words, the loss is the cross-entropy of the trace itself instead of the KL."""
        width = max(len(p) + len(t) for p, t, _ in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        keep = torch.zeros(len(batch), width, dtype=torch.bool)  # positions that predict a new token
        weight = torch.zeros(len(batch), width)
        for i, (p, t, w) in enumerate(batch):
            weight[i] = w
            ids[i, :len(p) + len(t)] = torch.tensor(p + t)
            keep[i, len(p) - 1:len(p) + len(t) - 1] = True
        following = ids.roll(-1, 1)[keep].cuda()
        ids, weight, keep = ids.cuda(), weight[keep].cuda(), keep.cuda()
        with torch.no_grad():
            target = F.log_softmax(teacher.lm_head(states(teacher, ids, [4])[4][keep]).float(), -1)
        total, hits = {}, {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inner = states(student, ids, depths)
        for d in depths:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student.lm_head(inner[d][keep])
            each = F.kl_div(F.log_softmax(logits.float(), -1), target, log_target=True, reduction="none").sum(-1)
            if words:
                each = F.cross_entropy(logits.float(), following, reduction="none")
            total[d] = (each * weight).sum()
            hits[d] = ((logits.argmax(-1) == target.argmax(-1)) * weight).sum().item()
        return total, hits, weight.sum().item()

    held = examples(args.held)[:args.held_traces]
    held_answers = forced(args.held) if args.answer_weight else []

    @torch.no_grad()
    def evaluate(held=held):
        kl, hit, count = defaultdict(float), defaultdict(int), 0
        for i in range(0, len(held), 8):
            a, b, n = losses(held[i:i + 8], [1, 2, 3, 4])
            count += n
            for d in a:
                kl[d] += a[d].item()
                hit[d] += b[d]
        return {d: [round(kl[d] / count, 4), round(hit[d] / count, 4)] for d in kl}

    def likelihood(batch):
        """Log-probability of every trace after --depths loops."""
        width = max(len(p) + len(t) for p, t in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        keep = torch.zeros(len(batch), width, dtype=torch.bool)
        for i, (p, t) in enumerate(batch):
            ids[i, :len(p) + len(t)] = torch.tensor(p + t)
            keep[i, len(p) - 1:len(p) + len(t) - 1] = True
        ids, keep = ids.cuda(), keep.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student.lm_head(states(student, ids, args.depths)[args.depths[0]][keep])
        each = -F.cross_entropy(logits.float(), ids.roll(-1, 1)[keep], reduction="none")
        return torch.zeros(len(batch), device="cuda").index_add(0, keep.nonzero()[:, 0], each)

    def both(pack):
        """Log-probabilities of the chosen and of the rejected traces."""
        return likelihood([(p, t) for p, *two in pack for t in two]).view(-1, 2).unbind(1)

    if args.loss == "pairs":
        pairs = [(prompt(questions[r["key"].split("/")[0]]["question"]), r["chosen"], r["rejected"])
                 for folder in args.traces for r in map(json.loads, (folder / "pairs.jsonl").open())]
        rng, size, packs = random.Random(args.seed), lambda e: len(e[0]) + max(len(e[1]), len(e[2])), []
        for _ in range(args.epochs):
            pack = []
            for e in sorted(pairs, key=lambda e: size(e) + rng.random() * 100):
                if pack and 2 * (len(pack) + 1) * max(map(size, pack + [e])) > args.batch_tokens:
                    packs.append(pack)
                    pack = []
                pack.append(e)
            packs.append(pack)
        rng.shuffle(packs)
        packs = packs[:args.max_steps or None]
        with torch.no_grad():  # the student is still the original here (or --start)
            before = [tuple(x.clone() for x in both(pack)) for pack in packs]
        print(f"{len(pairs)} pairs, {len(packs)} steps", flush=True)

        def pair_step(step):
            good, bad = both(packs[step - 1])
            margin = (good - before[step - 1][0]) - (bad - before[step - 1][1])
            return -F.logsigmoid(args.beta * margin).mean(), margin

    data = [] if args.loss == "pairs" else examples(args.traces) + (forced(args.traces) if args.answer_weight else [])
    rng = random.Random(args.seed)
    batches = []
    for _ in range(args.epochs):  # batches of similar length, in random order, at most --batch-tokens each
        order = sorted(data, key=lambda e: len(e[0]) + len(e[1]) + rng.random() * 100)
        pack = []
        for e in order:
            if pack and (len(pack) + 1) * max(len(p) + len(t) for p, t, _ in pack + [e]) > args.batch_tokens:
                batches.append(pack)
                pack = []
            pack.append(e)
        batches.append(pack)
    rng.shuffle(batches)
    batches = packs if args.loss == "pairs" else batches[:args.max_steps or None]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    warmup = max(1, min(100, len(batches) // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.1 + 0.45 * (1 + math.cos(math.pi * s / len(batches)))))
    log = {"depths": args.depths, "lr": args.lr, "epochs": args.epochs, "traces": len(data), "steps": len(batches),
           "start": str(args.start or args.model), "held": [[0, evaluate()]]}
    print(f"{len(data)} traces, {len(batches)} steps; held-out [KL, same top choice] per loops: {log['held'][0][1]}", flush=True)
    if held_answers:
        log["held answers"] = [[0, evaluate(held_answers)]]
        print(f"held-out answers: {log['held answers'][0][1]}", flush=True)
    running, seen, began = defaultdict(float), 0, time.time()
    for step, batch in enumerate(batches, 1):
        if args.loss == "pairs":
            loss, margin = pair_step(step)
            total, n = {"loss": loss.detach(), "margin": margin.detach().mean()}, 1
        else:
            total, _, n = losses(batch, args.depths, args.loss == "words")
            loss = sum(total.values()) / (n * len(total))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        seen += n
        for d in total:
            running[d] += total[d].item()
        if step % 50 == 0 or step == len(batches):
            print(f"step {step}/{len(batches)} kl " + " ".join(f"{d}:{v / seen:.4f}" for d, v in running.items())
                  + f" grad {norm.item():.2f} {(time.time() - began) / step:.2f} s/step "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)
            running, seen = defaultdict(float), 0
        if step % args.eval_every == 0 or step == len(batches):
            log["held"].append([step, evaluate()])
            print(f"held-out after {step}: {log['held'][-1][1]}", flush=True)
            if held_answers:
                log["held answers"].append([step, evaluate(held_answers)])
                print(f"held-out answers after {step}: {log['held answers'][-1][1]}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    if not args.no_save:
        for file in Path(args.model).iterdir():
            if file.suffix in (".json", ".py", ".txt"):
                shutil.copy(file, args.out / file.name)
        save_file({k: v.to(torch.bfloat16).contiguous().cpu() for k, v in student.state_dict().items()},
                  args.out / "model.safetensors", metadata={"format": "pt"})
        print("saved", args.out, flush=True)


def report(args):
    """--systems name:depth:folder[,folder...]:suffix, where the files are think<suffix>.jsonl and answer<suffix>.jsonl."""
    from experiments.ouro_depth_length_report import interval, mean, read, same

    questions = {q["id"]: q for path in args.questions_all for q in json.loads(path.read_text())}
    ends, systems, memo = {4, 2, 0}, {}, {}
    for text in args.systems:
        name, depth, folders, suffix = (text.split(":") + [""])[:4]
        depth, rows = int(depth), defaultdict(lambda: defaultdict(list))
        for folder in folders.split(","):
            answers = read(Path(folder) / f"answer{suffix}.jsonl")
            for key, trace in read(Path(folder) / f"think{suffix}.jsonl").items():
                q, tokens = key.split("/")[0], trace["tokens"]
                count = len(tokens) - (tokens[-1] in ends)
                limits = {f"loops {b}": b // depth for b in args.budgets} | {f"tokens {n}": n for n in args.tokens}
                for limit, most in limits.items():
                    cut = min(most, count)
                    if cut == count == len(tokens) and most > count:
                        continue  # the trace itself was stopped before this limit
                    answer = answers.get(f"{key}/{cut}")
                    if answer is None:
                        continue
                    pair = answer["answer"], questions[q]["target"]
                    if pair not in memo:
                        memo[pair] = same(*pair)
                    rows[limit][q].append((memo[pair], cut * depth, cut, cut < count or count == len(tokens)))
        systems[name] = rows
    out = {}
    base = args.systems[0].split(":")[0]
    for limit in [f"loops {b}" for b in args.budgets] + [f"tokens {n}" for n in args.tokens]:
        print(f"\n== {limit}")
        for part in ("all", "gsm8k", "math"):
            names = [q for q in questions if part == "all" or q.startswith(part)]
            for name, rows in systems.items():
                have = rows.get(limit, {})
                if any(q not in have for q in names) or len({len(have[q]) for q in names}) != 1:
                    continue
                per = [mean(r[0] for r in have[q]) for q in names]
                row = {"accuracy": mean(per), "loops": mean(mean(r[1] for r in have[q]) for q in names),
                       "tokens": mean(mean(r[2] for r in have[q]) for q in names),
                       "cut": mean(mean(r[3] for r in have[q]) for q in names)}
                text = f"{part:6s}{name:16s} {100 * row['accuracy']:.1f}%  {row['tokens']:.0f} tokens, {row['loops']:.0f} loops, cut {100 * row['cut']:.0f}%"
                first = systems[base].get(limit, {})
                if name != base and all(q in first for q in names):
                    diff = [x - mean(r[0] for r in first[q]) for x, q in zip(per, names)]
                    row["minus " + base] = [mean(diff), *interval(diff)]
                    text += "   minus {}: {:+.1f} [{:+.1f}, {:+.1f}]".format(base, *(100 * v for v in row["minus " + base]))
                out[f"{limit}/{part}/{name}"] = row
                print(text)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "sample", "select", "train", "report"])
    parser.add_argument("--model", help="the original model (teacher); for sample, the model that writes")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--questions-all", type=Path, nargs="+", help="train, report: question files")
    parser.add_argument("--data", type=Path, help="prepare: folder with gsm8k/ and math/")
    parser.add_argument("--exclude", type=Path, nargs="+", help="prepare: question files to stay away from")
    parser.add_argument("--dev", type=int, default=64, help="prepare: development questions per data set")
    parser.add_argument("--questions", type=Path, help="sample: question file")
    parser.add_argument("--part", type=int, nargs=2, default=(0, 0), help="sample: first and last question")
    parser.add_argument("--depth", type=int, help="sample: loops for every token")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--longest", type=int, default=1024, help="sample: most reasoning tokens")
    parser.add_argument("--cuts", type=int, nargs="*", default=[], help="sample: reasoning tokens to answer after")
    parser.add_argument("--say-budget", action="store_true", help="sample: state --longest in the prompt (ouro_budget_rl.py)")
    parser.add_argument("--memory", type=float, default=70)
    parser.add_argument("--minutes", type=float, default=80)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--traces", type=Path, nargs="+", help="train: folders with think.jsonl")
    parser.add_argument("--held", type=Path, nargs="+", help="train: folders with held-out traces")
    parser.add_argument("--held-traces", type=int, default=64)
    parser.add_argument("--start", help="train: student weights to start from (default: the original)")
    parser.add_argument("--depths", type=int, nargs="+", default=[2])
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--any", action="store_true", help="select: any correct trace, not the shortest")
    parser.add_argument("--loss", choices=["kl", "words", "pairs"], default="kl",
                        help="train: imitate the original after 4 loops, the words of the traces themselves, or prefer "
                             "the chosen over the rejected trace of select (DPO)")
    parser.add_argument("--beta", type=float, default=0.1, help="train --loss pairs: DPO beta")
    parser.add_argument("--answer-weight", type=float, default=0,
                        help="train: weight per token of answers after a cut (0: train on reasoning only)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-tokens", type=int, default=9000)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 2048])
    parser.add_argument("--tokens", type=int, nargs="*", default=[512, 1024])
    args = parser.parse_args()
    {"prepare": prepare, "sample": sample, "select": select, "train": train, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
