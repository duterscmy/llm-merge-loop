#!/usr/bin/env python
"""Loop more or write more? Fixed loop counts on Ouro-1.4B-Thinking at equal budgets.

Every token of one answer uses the same number of loops d, so all keys and values are exact. The
budget is counted in loops (d times the reasoning tokens written). One reasoning trace is generated
per question, depth and sample up to the largest budget; smaller budgets cut the same trace. After
the cut, or after the model's own </think>, the same short prefix asks for the boxed answer.

  prepare  (login node) choose training questions of GSM8K and MATH.
  think    generate reasoning traces; interrupted traces are saved and continued by the next job.
  answer   ask for the final answer after every budget.
  check    recompute greedy traces in one pass and count tokens that are still the top choice.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

LAYERS, HEADS, WIDTH = 24, 16, 128
BUDGETS = (1024, 2048, 4096, 8192)  # loops spent on reasoning tokens
ASK = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
ANSWER = "\n</think>\n\n**Final Answer**\n\\boxed{"


def boxed(text):
    """Content of the last \\boxed{...}."""
    start = text.rfind("\\boxed{")
    return None if start < 0 else closed(text[start + 7:])


def closed(text):
    """Text up to the brace that closes an already opened one; None if it never closes."""
    depth = 1
    for i, c in enumerate(text):
        depth += (c == "{") - (c == "}")
        if depth == 0:
            return text[:i]
    return None


def prepare(args):
    import pyarrow.parquet as pq

    rng, out = random.Random(0), []
    rows = pq.read_table(next(args.gsm8k.glob("train-*.parquet"))).to_pylist()
    for i in sorted(rng.sample(range(8, len(rows)), args.questions)):
        out.append({"id": f"gsm8k-{i}", "question": rows[i]["question"],
                    "target": rows[i]["answer"].split("####")[1].strip().replace(",", "")})
    rows = [(f"{path.parent.name}-{i}", row) for path in sorted(args.math.glob("*/train-*.parquet"))
            for i, row in enumerate(pq.read_table(path).to_pylist())]
    rows = [(name, row) for name, row in rows if boxed(row["solution"])]
    for name, row in rng.sample(rows, args.questions):
        out.append({"id": f"math-{name}", "question": row["problem"], "target": boxed(row["solution"]),
                    "level": row["level"]})
    (args.work / "questions.json").write_text(json.dumps(out))
    print(len(out), out[0], out[-1])


class Pool:
    """One row of preallocated keys and values per running request."""

    def __init__(self, rows, capacity, depth, layers=LAYERS):
        shape = (rows, HEADS, capacity, WIDTH)
        # Zeros, not empty: masked slots still enter attention with weight 0, and 0 x NaN left over in reused
        # memory (after training in the same process) would be NaN.
        self.keys, self.values = ([torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
                                   for _ in range(layers * depth)] for _ in range(2))
        self.length = torch.zeros(rows, dtype=torch.long, device="cuda")
        self.every, self.row, self.longest = torch.arange(rows, device="cuda"), None, 0

    def update(self, keys, values, slot, _=None):
        if self.row is not None:  # a whole prompt for one row
            self.keys[slot][self.row, :, :keys.shape[2]] = keys[0]
            self.values[slot][self.row, :, :keys.shape[2]] = values[0]
            return keys, values
        self.keys[slot][self.every, :, self.length] = keys[:, :, 0]
        self.values[slot][self.every, :, self.length] = values[:, :, 0]
        return self.keys[slot][:, :, :self.longest], self.values[slot][:, :, :self.longest]


def forward(model, ids, position, mask, pool, depth, rule=None):
    """Next-token logits. With rule = (base, threshold, temperature) a token uses loop ``base`` unless the
    entropy there is above the threshold; then it uses the last loop. A fourth item changes who goes deeper:
    "low" (entropy below the threshold) or "random" (each token with probability = threshold). All loops run for every token, so
    keys and values stay exact. Returns the logits and which rows went deeper."""
    body = model.model
    state = body.embed_tokens(ids)
    rotary = body.rotary_emb(state, position)
    for loop in range(depth):
        for layer in body.layers:
            state = layer(state, attention_mask=mask, position_ids=position, past_key_value=pool, use_cache=True,
                          cache_position=None, position_embeddings=rotary, current_ut=loop)
        state = body.norm(state)
        if rule and loop == rule[0] - 1:
            early = model.lm_head(state[:, -1]).float()
    logits = model.lm_head(state[:, -1]).float()
    if not rule:
        return logits, None
    entropy = torch.special.entr((early / rule[2]).softmax(-1)).sum(-1)
    kind = rule[3] if len(rule) > 3 else "high"
    if kind == "high":
        deeper = entropy > rule[1]
    elif kind == "low":
        deeper = entropy < rule[1]
    else:
        deeper = torch.rand(entropy.shape, device=entropy.device) < rule[1]
    return torch.where(deeper[:, None], logits, early), deeper


@torch.no_grad()
def serve(model, requests, depth, capacity, temperature, stopped, deadline, memory=46e9, rule=None):
    """Continuous batching. Yields (request, tokens, finished); at the deadline, what is still running.
    With a rule (see forward), request["deeper"] lists for every new token whether it went deeper."""
    layers = model.config.num_hidden_layers  # 24 for Ouro-1.4B, 48 for Ouro-2.6B
    rows = max(1, min(len(requests), int(memory / (capacity * depth * layers * HEADS * WIDTH * 4))))
    print(f"depth {depth}: {len(requests)} requests, {rows} at a time", flush=True)
    pool, waiting, running = Pool(rows, capacity, depth, layers), list(reversed(requests)), [None] * rows
    token = torch.zeros(rows, dtype=torch.long, device="cuda")

    def pick(logits):
        if not temperature:
            return logits.argmax(-1)
        return torch.multinomial((logits / temperature).softmax(-1), 1)[:, 0]

    steps, started = 0, time.time()
    while True:
        for row in range(rows):
            while running[row] is None and waiting and time.time() < deadline:
                request = waiting.pop()
                ids = torch.tensor([request["ids"]], device="cuda")
                pool.row = row
                logits, deeper = forward(model, ids, torch.arange(ids.shape[1], device="cuda")[None], None, pool,
                                         depth, rule)
                first = pick(logits)
                request["deeper"] = [] if deeper is None else [int(deeper[0])]
                pool.row, pool.length[row], token[row] = None, ids.shape[1], first[0]
                tokens = [first.item()]
                if stopped(tokens) or len(tokens) >= request["limit"]:
                    yield request, tokens, True
                else:
                    running[row] = request, tokens
        if not any(running):
            break
        if time.time() > deadline:
            for item in filter(None, running):
                yield *item, False
            break
        pool.longest = int(pool.length.max()) + 1
        mask = (torch.arange(pool.longest, device="cuda")[None] <= pool.length[:, None])[:, None, None]
        logits, deeper = forward(model, token[:, None], pool.length[:, None], mask, pool, depth, rule)
        token, deeper = pick(logits), None if deeper is None else deeper.tolist()
        busy = torch.tensor([r is not None for r in running], device="cuda")
        pool.length = torch.where(busy, pool.length + 1, 0)
        steps += 1
        for row, new in enumerate(token.tolist()):
            if running[row] is None:
                continue
            request, tokens = running[row]
            tokens.append(new)
            if deeper is not None:
                request["deeper"].append(int(deeper[row]))
            if stopped(tokens) or len(tokens) >= request["limit"]:
                running[row] = None
                yield request, tokens, True
        if steps % 2000 == 0:
            print(f"  step {steps}, {(time.time() - started) / steps * 1000:.0f} ms each, "
                  f"{len(waiting)} waiting", flush=True)
    print(f"  {steps} steps in {time.time() - started:.0f} s", flush=True)


def read(path):
    """Last record per key."""
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["key"]: r for r in records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "think", "answer", "check"])
    parser.add_argument("--model")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--name", default="greedy", help="prefix of the output files")
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 3, 2, 1])
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--first-sample", type=int, default=0, help="number of the first sample, to add to an older run")
    parser.add_argument("--seed", type=int, help="use a new one for every job, or jobs repeat the same random stream")
    parser.add_argument("--memory", type=float, default=46, help="GB for keys and values")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--budget", type=int, default=BUDGETS[-1], help="largest budget in loops")
    parser.add_argument("--questions", type=int, default=64, help="per data set")
    parser.add_argument("--limit", type=int, default=0, help="use only every n-th question")
    parser.add_argument("--minutes", type=float, default=26)
    parser.add_argument("--gsm8k", type=Path)
    parser.add_argument("--math", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        return prepare(args)

    from transformers import AutoTokenizer

    from experiments.ouro_tta import load

    deadline = time.time() + 60 * args.minutes
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = load(args, torch.bfloat16)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    questions = json.loads((args.work / "questions.json").read_text())[::args.limit or 1]
    prompts = {q["id"]: tokenizer(tokenizer.apply_chat_template(
        [{"role": "user", "content": q["question"] + ASK}], tokenize=False, add_generation_prompt=True,
        enable_thinking=True)).input_ids for q in questions}
    end = tokenizer.convert_tokens_to_ids("</think>")
    ends = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    single = end is not None and end != tokenizer.unk_token_id
    print("</think> is one token:", single, flush=True)

    def thought(tokens):
        return tokens[-1] in ends or (tokens[-1] == end if single else "</think>" in tokenizer.decode(tokens[-8:]))

    def answered(tokens):
        return tokens[-1] in ends or closed(tokenizer.decode(tokens)) is not None

    for depth in args.depths:
        path = args.work / f"{args.name}-think-{depth}.jsonl"
        traces, longest = read(path), args.budget // depth
        if args.stage == "check":
            same = total = 0
            for key, trace in list(traces.items())[:12]:
                prompt = prompts[key.split("/")[0]]
                ids = torch.tensor([prompt + trace["tokens"]], device="cuda")
                with torch.no_grad():
                    body = model.model
                    state, place = body.embed_tokens(ids), torch.arange(ids.shape[1], device="cuda")[None]
                    rotary = body.rotary_emb(state, place)
                    for loop in range(depth):
                        for layer in body.layers:
                            state = layer(state, attention_mask=None, position_ids=place, past_key_value=None,
                                          use_cache=False, cache_position=None, position_embeddings=rotary,
                                          current_ut=loop)
                        state = body.norm(state)
                    top = model.lm_head(state[0, len(prompt) - 1:-1]).argmax(-1)
                same += (top == ids[0, len(prompt):]).sum().item()
                total += len(top)
            print(f"check depth {depth}: {same}/{total} = {same / max(total, 1):.4f}", flush=True)
        elif args.stage == "think":
            requests = []
            for sample in range(args.first_sample, args.first_sample + args.samples):
                for name, ids in prompts.items():
                    key = f"{name}/{sample}"
                    old = traces.get(key, {"tokens": [], "finished": False})
                    if not old["finished"] and len(old["tokens"]) < longest:
                        requests.append({"key": key, "old": old["tokens"], "ids": ids + old["tokens"],
                                         "limit": longest - len(old["tokens"])})
            if not requests or time.time() > deadline:
                continue
            capacity = max(map(len, prompts.values())) + longest + 1
            with path.open("a") as file:
                for request, tokens, _ in serve(model, requests, depth, capacity, args.temperature, thought, deadline,
                                                    args.memory * 1e9):
                    print(json.dumps({"key": request["key"], "tokens": request["old"] + tokens,
                                      "finished": thought(tokens)}), file=file, flush=True)
        else:
            out = args.work / f"{args.name}-answer-{depth}.jsonl"
            done, requests = read(out), []
            suffix = tokenizer(ANSWER, add_special_tokens=False).input_ids
            for key, trace in traces.items():
                name = key.split("/")[0]
                if name not in prompts or not (trace["finished"] or len(trace["tokens"]) >= longest):
                    continue
                whole = tokenizer.decode(trace["tokens"])
                body = trace["tokens"]
                if trace["finished"]:  # drop the end marker itself; the common answer prefix has its own
                    body = tokenizer(whole.split("</think>")[0].rstrip(), add_special_tokens=False).input_ids \
                        if not single else body[:-1]
                for cut in sorted({min(b // depth, len(body)) for b in BUDGETS if b <= args.budget}):
                    if f"{key}/{cut}" not in done:
                        requests.append({"key": f"{key}/{cut}", "ids": prompts[name] + body[:cut] + suffix,
                                         "limit": 64, "natural": trace["finished"] and cut == len(body)})
            if not requests or time.time() > deadline:
                continue
            requests.sort(key=lambda r: -len(r["ids"]))
            capacity = len(requests[0]["ids"]) + 65
            with out.open("a") as file:
                for request, tokens, finished in serve(model, requests, depth, capacity, 0.0, answered, deadline,
                                                      args.memory * 1e9):
                    if finished:
                        text = tokenizer.decode(tokens)
                        print(json.dumps({"key": request["key"], "natural": request["natural"],
                                          "answer": closed(text), "text": text}), file=file, flush=True)
        torch.cuda.empty_cache()
    print("done" if time.time() < deadline else "time is up, submit again", flush=True)


if __name__ == "__main__":
    main()
