#!/usr/bin/env python
"""A learned controller that decides per token how many loops Ouro-1.4B-Thinking runs, within a budget counted in loops.

The model is frozen (the budget-RL model, step 300 of ouro_budget_rl.py). Every token runs 2 loops; after loop 2 and
after loop 3 a small network decides whether to run one more loop (at most 4). The budget B is the sum of the loops of
all reasoning tokens. The prompt states B / 2 reasoning tokens, as the RL model was trained (B 1024 -> 512 tokens,
2048 -> 1024). When the next token can no longer get its 2 loops, the reasoning is cut and the model is asked for the
boxed answer (greedy, 2 loops, not counted), as in all other experiments. Reward: 1 if that answer is right.

Exact keys and values: all 4 loops run for every token, so a token that goes deeper sees the exact deeper keys and
values of all earlier tokens. This is what a lazy catch-up pass computes (ouro_catchup_bench.py), so the traces are
the same as with catch-up; only the time differs. The budget counts the loops the tokens chose.

What the controller sees after loop k (k = 2, 3): entropy after loops k and k - 1, top probability, how far loop k
moved the next-token distribution (KL) and the hidden state, the score of Ouro's own exit gate, the loops spent so far
(as a share of B), the tokens written (as a share of B / 2), which budget, and a 16-number projection of the hidden
state. At the start it is the entropy rule of ouro_token_policy.py ("mix": 4 loops where the entropy after loop 2 is
above 0.638, else 2), made soft so that RL can explore around it; deciding greedily (probability above 1/2) it acts
exactly like that rule.

Training: GRPO, 8 traces per question, advantage = (reward - group mean) / group std, flat groups skipped, loss
averaged over all decisions that were not forced. The 8 traces of one question share the random numbers that sample
the tokens (common random numbers): they differ only through the controller's choices and what follows from them,
so the reward differences say more about those choices. This keeps the gradient unbiased: for the controller, token
sampling is part of the environment. Evaluation uses the same trick across groups, so paired differences are tighter.

  train   torchrun, questions from pick (questions the RL model gets right in some but not all of 8 tries)
  check   (1 GPU) the controller at its start must reproduce the rule, the rule with an unreachable threshold must
          reproduce plain 2 loops, and recomputed log-probabilities must match the sampled ones
  eval    one group on one budget: 2 (every token 2 loops), rule, rand (4 loops with probability --share), ctrl
  report  (CPU) accuracy, loops, tokens and paired differences
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

BASE, DEEP, TEMPERATURE, THRESHOLD = 2, 4, 0.7, 0.638
# budget in loops -> reasoning tokens stated in the prompt (B / 2, as the RL model was trained: 1024 -> 512 ...)
NAMES = ["logH*first", "first", "second", "logH", "logH before", "log top p", "log KL", "log change", "exit gate",
         "spent share", "written share", "budget 2048"]
SCALE = [5, 1, 1, 5, 5, 5, 5, 5, 5, 1, 1, 1]


def controller_class():
    import torch
    from torch import nn

    class Controller(nn.Module):
        """Logit of "one more loop" from the scalar features and the hidden state after the current loop."""

        def __init__(self, width=2048, rank=16, hidden=64, slope=1.5, keep=2.0):
            super().__init__()
            self.linear = nn.Linear(len(NAMES), 1)
            self.norm = nn.LayerNorm(width, elementwise_affine=False)
            self.project = nn.Linear(width, rank)
            self.mlp = nn.Sequential(nn.Linear(len(NAMES) + rank, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            with torch.no_grad():  # start: the entropy rule after loop 2, mostly one more loop after loop 3
                self.linear.weight.zero_()
                self.linear.bias.zero_()
                self.linear.weight[0, 0] = slope
                self.linear.weight[0, 1] = -slope * math.log(THRESHOLD)
                self.linear.weight[0, 2] = keep
                self.mlp[-1].weight.zero_()
                self.mlp[-1].bias.zero_()
            self.register_buffer("scale", torch.tensor(SCALE, dtype=torch.float32))

        def forward(self, x, h):
            extra = self.mlp(torch.cat([x / self.scale, self.project(self.norm(h.float()))], -1))
            return (self.linear(x) + extra)[..., 0]

    return Controller


class Noise:
    """Uniform numbers per (key, step): rows with the same key and step draw the same token-sampling noise."""

    def __init__(self, vocab, seed):
        import torch
        self.torch, self.vocab, self.seed = torch, vocab, seed
        self.generator = torch.Generator(device="cuda")

    def gumbel(self, keys, step):
        torch = self.torch
        unique = sorted(set(keys))
        draws = []
        for key in unique:
            self.generator.manual_seed(self.seed + key * 1_000_003 + step * 7919)
            draws.append(torch.rand(self.vocab, generator=self.generator, device="cuda"))
        where = {k: i for i, k in enumerate(unique)}
        u = torch.stack(draws)[torch.tensor([where[k] for k in keys], device="cuda")]
        return -torch.log(-torch.log(u.clamp(1e-10, 1 - 1e-7)))


def run_loops(model, ids, position, mask, pool, loops):
    """States after each loop (after the norm), at the last position."""
    body = model.model
    state = body.embed_tokens(ids)
    rotary = body.rotary_emb(state, position)
    outs = []
    for loop in range(loops):
        for layer in body.layers:
            state = layer(state, attention_mask=mask, position_ids=position, past_key_value=pool, use_cache=True,
                          cache_position=None, position_embeddings=rotary, current_ut=loop)
        state = body.norm(state)
        outs.append(state[:, -1])
    return outs


def features(model, outs, spent, written, budget):
    """Logits after every loop and the features of the decisions after loops 2 and 3: (rows, 2, len(NAMES))."""
    import torch
    logits = [model.lm_head(h).float() for h in outs]
    if len(outs) < DEEP:
        return logits, None
    logp = [torch.log_softmax(x / TEMPERATURE, -1) for x in logits]
    entropy = [torch.special.entr(x.exp()).sum(-1) for x in logp]
    gates = [model.model.early_exit_gate(h).float()[:, 0] for h in outs]
    rows = []
    for k in (2, 3):
        i, first = k - 1, float(k == 2)
        now, before = entropy[i].clamp_min(1e-8).log(), entropy[i - 1].clamp_min(1e-8).log()
        kl = (logp[i].exp() * (logp[i] - logp[i - 1])).sum(-1).clamp_min(0)
        a, b = outs[i].float(), outs[i - 1].float()
        change = ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)).clamp_min(1e-8).log()
        one = torch.ones_like(now)
        rows.append(torch.stack([now * first, one * first, one * (1 - first), now, before, logp[i].amax(-1),
                                 (kl + 1e-6).log(), change, gates[i], (spent + k) / budget, written / (budget / BASE),
                                 (budget == 2048).float()], -1))
    return logits, torch.stack(rows, 1)


def generate(model, prompts, budgets, keys, noise, mode, controller=None, share=0.0, threshold=THRESHOLD,
             record=False, memory=72e9, deep=DEEP, quantile=0.5, probe=None, tau=1.0, max_tokens=None,
             share4=None):
    """Reasoning traces in static batches. mode: "2", "3" (every token that many loops), "rule", "rand",
    "ctrl" (greedy decisions), "sample", or "softgate" / "softgate-greedy" (ouro_depth_rl.py: after loop k = 2, 3
    one more loop with probability sigmoid((logit(quantile) - logit(cdf_k)) / tau), cdf_k the cumulative exit
    probability of the gate; greedy is exactly the "gate" rule).
    Every row also gets per token: "logp" (log-probability of the sampled token at the sampling temperature), "go"
    and "free" (the two decisions after loops 2 and 3, and which of them were not forced), and "p" (probability of
    one more loop at each decision; softgate modes only).
    Returns per row a dict with the tokens, the depth of every token, whether the model ended the reasoning itself, and
    with record=True the decisions (features, hidden states, actions, probabilities) that were not forced."""
    import torch

    from experiments.ouro_depth_length import HEADS, WIDTH, Pool

    loops = {"2": 2, "3": 3}.get(mode, DEEP)
    out = [None] * len(prompts)
    steps = max(budgets) // BASE if max_tokens is None else min(max(budgets) // BASE, max_tokens)
    capacity = max(map(len, prompts)) + steps + 2
    # the batch size always as for 4 loops, so that every group sees the same batches (same numerics, same noise)
    layers = model.config.num_hidden_layers  # 24 for Ouro-1.4B, 48 for Ouro-2.6B
    size = max(1, min(len(prompts), int(memory / (capacity * DEEP * layers * HEADS * WIDTH * 4))))
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    ends = generate.ends
    for begin in range(0, len(order), size):
        part = order[begin:begin + size]
        rows = len(part)
        pool = Pool(rows, capacity, loops, layers)
        budget = torch.tensor([budgets[i] for i in part], device="cuda", dtype=torch.float32)
        spent = torch.zeros(rows, device="cuda")
        written = torch.zeros(rows, device="cuda")
        active = torch.ones(rows, dtype=torch.bool, device="cuda")
        tokens, depths, natural = [[] for _ in part], [[] for _ in part], [False] * rows
        logps, gos, frees, probs = ([[] for _ in part] for _ in range(4))
        p = None
        logs = []
        token = torch.zeros(rows, dtype=torch.long, device="cuda")
        for step in range(steps + 1):
            if step == 0:  # prompts one by one
                outs = [[] for _ in range(loops)]
                for r, i in enumerate(part):
                    ids = torch.tensor([prompts[i]], device="cuda")
                    pool.row = r
                    for k, h in enumerate(run_loops(model, ids, torch.arange(ids.shape[1], device="cuda")[None],
                                                    None, pool, loops)):
                        outs[k].append(h)
                    pool.length[r] = ids.shape[1]
                pool.row = None
                outs = [torch.cat(h) for h in outs]
            else:
                pool.longest = int(pool.length.max()) + 1
                mask = (torch.arange(pool.longest, device="cuda")[None] <= pool.length[:, None])[:, None, None]
                outs = run_loops(model, token[:, None], pool.length[:, None], mask, pool, loops)
                pool.length = pool.length + 1
            active &= spent + BASE <= budget
            if max_tokens is not None:
                active &= written < max_tokens
            if not active.any():
                break
            logits, x = features(model, outs, spent, written, budget)
            go = torch.zeros(rows, 2, dtype=torch.bool, device="cuda")
            free = torch.stack([active & (spent + 3 <= budget), active & (spent + 4 <= budget)], 1)
            if mode == "rule":
                go[:, 0] = x[:, 0, 3].exp() > threshold
                go[:, 1] = deep == DEEP  # deep 3: a chosen token stops after the third loop
            if mode in ("gate", "softgate", "softgate-greedy") or probe is not None:
                # the model's own exit gate with the paper's rule: stop at the first loop where the cumulative exit
                # probability reaches `quantile`; never fewer than 2 loops
                stay = torch.ones(rows, device="cuda")
                cdf = []
                for h in outs[:3]:
                    stay = stay * (1 - torch.sigmoid(model.model.early_exit_gate(h).float()[:, 0]))
                    cdf.append(1 - stay)
                if mode == "gate":
                    go[:, 0] = cdf[1] < quantile
                    go[:, 1] = (cdf[2] < quantile) & (deep == DEEP)
                if probe is not None:
                    probe.append(torch.stack([cdf[1], cdf[2], x[:, 0, 3].exp()], 1)[active].cpu())
            if mode == "rand":
                go[:, 0] = torch.rand(rows, device="cuda") < share
                # share4 (ouro_depth_rl.py mode rand): a fourth loop with this probability; default as before
                go[:, 1] = (deep == DEEP) if share4 is None else (torch.rand(rows, device="cuda") < share4)
            elif mode in ("softgate", "softgate-greedy"):
                logit = lambda c: torch.log(c.clamp(1e-6, 1 - 1e-6)) - torch.log1p(-c.clamp(1e-6, 1 - 1e-6))
                q = torch.tensor(quantile, device="cuda")
                p = torch.sigmoid((logit(q) - torch.stack([logit(cdf[1]), logit(cdf[2])], 1)) / tau)
                go = p > 0.5 if mode == "softgate-greedy" else torch.rand_like(p) < p
                go[:, 1] &= deep == DEEP
            elif mode in ("ctrl", "sample"):
                h = torch.stack(outs[1:3], 1)
                with torch.no_grad():
                    p = torch.sigmoid(controller(x, h))
                go = p > 0.5 if mode == "ctrl" else torch.rand_like(p) < p
            go &= free
            go[:, 1] &= go[:, 0]
            free[:, 1] &= go[:, 0]
            depth = BASE + go.sum(1) if mode != "3" else torch.full((rows,), 3, device="cuda")
            active &= spent + depth <= budget  # only for 3 loops: the last token may not fit
            if record:
                logs.append((step, None, x, torch.stack(outs[1:3], 1), go.clone(), free.clone()))
            chosen = torch.stack(logits, 1)[torch.arange(rows, device="cuda"), depth - 1] if loops == DEEP else logits[-1]
            if not active.any():
                break
            token = (chosen / TEMPERATURE + noise.gumbel([keys[i] for i in part], step)).argmax(-1)
            took = torch.log_softmax(chosen / TEMPERATURE, -1).gather(1, token[:, None])[:, 0]
            spent = torch.where(active, spent + depth, spent)
            written = torch.where(active, written + 1, written)
            took_, go_, free_ = took.tolist(), go.tolist(), free.tolist()
            p_ = p.tolist() if p is not None else None
            for r, (t, d, a) in enumerate(zip(token.tolist(), depth.tolist(), active.tolist())):
                if a:
                    tokens[r].append(t)
                    depths[r].append(d)
                    logps[r].append(took_[r])
                    gos[r].append(go_[r])
                    frees[r].append(free_[r])
                    if p_ is not None:
                        probs[r].append(p_[r])
                    if t in ends:
                        natural[r] = True
            active &= ~torch.tensor([n for n in natural], device="cuda")
        for r, i in enumerate(part):
            out[i] = {"tokens": tokens[r], "depths": depths[r], "natural": natural[r], "logp": logps[r],
                      "go": gos[r], "free": frees[r], "p": probs[r]}
        if record:  # per row: features, hidden states and actions of the decisions that were not forced
            x, h, go, free = (torch.stack([entry[j] for entry in logs], 1) for j in (2, 3, 4, 5))
            for r, i in enumerate(part):
                keep = free[r]
                out[i]["decisions"] = (x[r][keep], h[r][keep], go[r][keep])
        del pool
        torch.cuda.empty_cache()
    return out


def answers(model, prompts, traces, suffix, memory=40e9, depth=BASE):
    """Greedy boxed answer after each trace (`depth` loops, continuous batching)."""
    from experiments.ouro_depth_length import closed, serve

    ends = generate.ends
    asks = []
    for i, (p, t) in enumerate(zip(prompts, traces)):
        body = t["tokens"][:-1] if t["tokens"] and t["tokens"][-1] in ends else t["tokens"]
        asks.append({"key": i, "ids": p + body + suffix, "limit": 64})
    asks.sort(key=lambda r: -len(r["ids"]))
    found = [None] * len(prompts)
    stopped = lambda tokens: tokens[-1] in ends or closed(answers.tokenizer.decode(tokens)) is not None
    for r, tokens, finished in serve(model, asks, depth, len(asks[0]["ids"]) + 65, 0.0, stopped, float("inf"), memory):
        found[r["key"]] = closed(answers.tokenizer.decode(tokens)) if finished else None
    return found


def setup_model(args):
    import torch
    from transformers import AutoTokenizer

    from experiments.ouro_depth_length import ANSWER, ASK
    from experiments.ouro_tta import load

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    generate.ends = {tokenizer.convert_tokens_to_ids(t) for t in ("</think>", "<|im_end|>", "<|endoftext|>")}
    answers.tokenizer = tokenizer

    def prompt(question, budget):
        text = question + ASK + ("" if getattr(args, "plain_prompt", False) else
                                 f" Keep your thinking within {budget // BASE} tokens.")
        return tokenizer(tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=True)).input_ids
    model = load(args, torch.bfloat16)
    suffix = tokenizer(ANSWER, add_special_tokens=False).input_ids
    return model, prompt, suffix


def summary(trace):
    d = trace["depths"]
    return {"tokens": len(d), "loops": sum(d), "depth counts": [d.count(k) for k in (2, 3, 4)],
            "natural": trace["natural"]}


def train(args):
    import torch
    import torch.distributed as dist

    from experiments.ouro_depth_length_report import same

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl")
    say = print if rank == 0 else (lambda *a, **k: None)
    deadline = time.time() + 60 * args.minutes
    model, prompt, suffix = setup_model(args)
    pools = {b: json.loads(f.read_text()) for b, f in zip(args.budgets, args.questions)}
    say({b: len(p) for b, p in pools.items()}, flush=True)
    controller = controller_class()().cuda()
    slow = [p for n, p in controller.named_parameters() if not n.startswith("linear")]
    optimizer = torch.optim.Adam([{"params": controller.linear.parameters(), "lr": args.lr_linear},
                                  {"params": slow, "lr": args.lr}])
    if args.start:
        state = torch.load(args.start, map_location="cuda")
        controller.load_state_dict(state["controller"])
        optimizer.load_state_dict(state["optimizer"])
        say("continuing from", args.start, flush=True)
    noise = Noise(model.lm_head.out_features, args.seed * 7_777_777)
    torch.manual_seed(args.seed * 1000 + rank)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("a") if rank == 0 else None

    def save(step):
        if rank == 0:
            torch.save({"controller": controller.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                       args.out / f"step-{step}.pt")

    for step in range(args.first_step + 1, args.steps + 1):
        tick = time.time()
        slot = (step - 1) * world + rank
        b = args.budgets[slot % len(args.budgets)]
        pool = pools[b]
        many = args.questions_per_gpu[args.budgets.index(b)]
        offset = (slot // len(args.budgets)) * many
        mine = [pool[(offset + j) % len(pool)] for j in range(many)]
        prompts, keys = [], []
        for j, q in enumerate(mine):
            for _ in range(args.group):
                prompts.append(prompt(q["question"], b))
                keys.append(slot * 100 + j)
        traces = generate(model, prompts, [b] * len(prompts), keys, noise, "sample", controller, record=True,
                          memory=args.memory * 1e9)
        sampled = time.time() - tick
        found = answers(model, prompts, traces, suffix)
        reward = [float(same(a, mine[i // args.group]["target"])) for i, a in enumerate(found)]
        xs, hs, acts, weights = [], [], [], []
        stats = torch.zeros(9, device="cuda")
        stats[8] = many
        for j in range(many):
            group = list(range(j * args.group, (j + 1) * args.group))
            scores = torch.tensor([reward[i] for i in group])
            spread = scores.std().item()
            stats[0] += scores.mean().item()
            stats[1] += spread == 0
            if spread == 0:
                continue
            for i in group:
                advantage = (reward[i] - scores.mean().item()) / (spread + 1e-6)
                x, h, go = traces[i]["decisions"]
                xs.append(x)
                hs.append(h)
                acts.append(go)
                weights.append(torch.full((len(go),), advantage, device="cuda"))
        for t in traces:
            s = summary(t)
            stats[2] += s["tokens"]
            stats[3] += s["loops"]
            stats[4] += s["depth counts"][1] + s["depth counts"][2]
            stats[5] += s["natural"]
        stats[6] += len(traces)
        stats[7] += sum(len(w) for w in weights)
        if world > 1:
            dist.all_reduce(stats)
        count = stats[7].clamp(min=1)
        optimizer.zero_grad(set_to_none=True)
        drift = 0.0
        if weights and sum(len(w) for w in weights):
            x, h = torch.cat(xs), torch.cat(hs)
            act, weight = torch.cat(acts).float(), torch.cat(weights)
            for chunk in range(0, len(weight), 65536):
                part = slice(chunk, chunk + 65536)
                logit = controller(x[part], h[part])
                logp = -torch.nn.functional.binary_cross_entropy_with_logits(logit, act[part], reduction="none")
                (-(weight[part] * logp).sum() / count).backward()
                if chunk == 0:
                    with torch.no_grad():  # logp is already the log-probability of the action taken
                        drift = float(logp.exp().mean())
        else:
            logit = controller(torch.zeros(1, len(NAMES), device="cuda"), torch.zeros(1, 2048, device="cuda"))
            (0 * logit.sum()).backward()  # every rank takes part in the all-reduce
        if world > 1:
            for p in controller.parameters():
                dist.all_reduce(p.grad)
        norm = torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
        optimizer.step()
        s = stats.tolist()
        row = {"step": step, "reward": s[0] / s[8], "flat": s[1] / s[8],
               "tokens": s[2] / s[6], "loops": s[3] / s[6], "deeper share": s[4] / max(s[2], 1), "ended": s[5] / s[6],
               "decisions": int(s[7]), "p(sampled action) of rank 0": round(drift, 4), "grad": norm.item(),
               "linear": [round(v, 3) for v in controller.linear.weight[0].tolist()], "bias": controller.linear.bias.item(),
               "sample s": round(sampled), "step s": round(time.time() - tick)}
        say(json.dumps(row), flush=True)
        if log:
            print(json.dumps(row), file=log, flush=True)
        out_of_time = time.time() + 1.3 * (time.time() - tick) > deadline
        if step % args.save_every == 0 or step == args.steps or out_of_time:
            save(step)
        if out_of_time:
            say("stopping: time", flush=True)
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def evaluate(args):
    import torch

    from experiments.ouro_depth_length_report import same

    model, prompt, suffix = setup_model(args)
    questions = json.loads(args.questions[0].read_text())
    first, last = args.part
    chosen = list(range(len(questions)))[first:last or None]
    controller = None
    if args.group == "ctrl":
        controller = controller_class()().cuda()
        if args.controller:
            controller.load_state_dict(torch.load(args.controller, map_location="cuda")["controller"])
    noise = Noise(model.lm_head.out_features, args.seed * 7_777_777)
    torch.manual_seed(args.seed)
    b = args.budgets[0]
    prompts, keys, names = [], [], []
    for i in chosen:
        for n in range(args.samples):
            prompts.append(prompt(questions[i]["question"], b))
            # "index": the question's position in the full file, so a subset draws the same samples as the full run
            keys.append(questions[i].get("index", i) * 16 + n)
            names.append((i, n))
    began = time.time()
    traces = generate(model, prompts, [b] * len(prompts), keys, noise, args.group, controller, share=args.share,
                      threshold=args.threshold, memory=args.memory * 1e9, deep=args.deep,
                      quantile=args.quantile, max_tokens=args.max_tokens)
    thought = time.time() - began
    found = answers(model, prompts, traces, suffix, depth=args.answer_depth)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"eval-{args.group}-{b}-{first}.jsonl").open("w") as file:
        for (i, n), t, a in zip(names, traces, found):
            print(json.dumps({"key": f"{questions[i]['id']}/{n}", "budget": b, **summary(t), "answer": a,
                              "correct": bool(same(a, questions[i]["target"]))}), file=file)
    if args.save_depths:  # the token and loop count of every reasoning token, e.g. to replay them for timing
        with (args.out / f"depths-{args.group}-{b}-{first}.jsonl").open("w") as file:
            for (i, n), t, p in zip(names, traces, prompts):
                print(json.dumps({"key": f"{questions[i]['id']}/{n}", "prompt": p, "tokens": t["tokens"],
                                  "depths": t["depths"]}), file=file)
    print(f"{len(traces)} traces in {thought:.0f} s, answers {time.time() - began - thought:.0f} s", flush=True)


def gates(args):
    """How the exit gate is distributed on traces of the entropy rule: thresholds for a wanted amount of deepening."""
    import torch

    model, prompt, suffix = setup_model(args)
    questions = json.loads(args.questions[0].read_text())
    questions = questions[::max(1, len(questions) // args.check_questions)][:args.check_questions]
    b = args.budgets[0]
    prompts = [prompt(q["question"], b) for q in questions for _ in range(2)]
    probe = []
    generate(model, prompts, [b] * len(prompts), list(range(len(prompts))), Noise(model.lm_head.out_features, 5),
             "rule", memory=args.memory * 1e9, probe=probe)
    v = torch.cat(probe)
    c2, c3, entropy = v[:, 0], v[:, 1], v[:, 2]
    print(f"{len(v)} tokens; entropy rule deepens {float((entropy > THRESHOLD).float().mean()):.3f}", flush=True)
    print("cumulative exit probability after loop 2, quantiles 1 5 10 25 50 75 90 95 99 %:",
          [round(float(torch.quantile(c2, q)), 4) for q in (.01, .05, .1, .25, .5, .75, .9, .95, .99)])
    print("after loop 3:", [round(float(torch.quantile(c3, q)), 4) for q in (.01, .05, .1, .25, .5, .75, .9, .95, .99)])
    rank = lambda a: a.argsort().argsort().float()
    print("rank correlation of entropy with the probability after loop 2:",
          round(float(torch.corrcoef(torch.stack([rank(entropy), rank(c2)]))[0, 1]), 3))
    for q in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
        third, fourth = c2 < q, (c2 < q) & (c3 < q)
        both = float(((entropy > THRESHOLD) & third).float().mean())
        print(f"  quantile {q}: 3rd loop {float(third.float().mean()):.3f}, 4th loop {float(fourth.float().mean()):.3f}, "
              f"extra loops per token {float(third.float().mean() + fourth.float().mean()):.3f}; "
              f"also chosen by entropy {both:.3f}", flush=True)
    for want in (0.358, 0.558):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            extra = float((c2 < mid).float().mean() + ((c2 < mid) & (c3 < mid)).float().mean())
            lo, hi = (mid, hi) if extra < want else (lo, mid)
        print(f"  {want} extra loops per token at quantile {hi:.6f}", flush=True)


def check(args):
    """Runs on a few questions; exits with an error if a check fails."""
    import torch

    model, prompt, suffix = setup_model(args)
    questions = json.loads(args.questions[0].read_text())[:args.check_questions]
    noise = Noise(model.lm_head.out_features, 5)
    good = True
    for b in args.budgets:
        prompts = [prompt(q["question"], b) for q in questions]
        keys = list(range(len(prompts)))
        run = lambda mode, **kw: generate(model, prompts, [b] * len(prompts), keys, noise, mode, memory=args.memory * 1e9, **kw)
        tick = time.time()
        plain = run("2")
        t2 = time.time() - tick
        again = run("2")
        tick = time.time()
        never = run("rule", threshold=1e9)
        t4 = time.time() - tick
        steps = max(len(t["tokens"]) for t in plain)

        def common(a, c):  # tokens before the first difference
            return next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), min(len(a), len(c)))
        twice = [common(a["tokens"], c["tokens"]) for a, c in zip(plain, again)]
        mixed = [common(a["tokens"], c["tokens"]) for a, c in zip(plain, never)]
        # decoding on the GPU is not bitwise repeatable, so the rule that never goes deeper is compared with the
        # difference between two runs of plain 2 loops
        print(f"budget {b}: tokens before the first difference: plain twice {sum(twice)}, plain vs rule that never "
              f"goes deeper {sum(mixed)} (of {sum(len(t['tokens']) for t in plain)}); {t2:.0f} s vs {t4:.0f} s for "
              f"about {steps} steps", flush=True)
        good &= sum(mixed) >= 0.5 * sum(twice)
        rule = run("rule")
        controller = controller_class()().cuda()
        share = sum(sum(d > 2 for d in t["depths"]) for t in rule) / sum(len(t["depths"]) for t in rule)
        print(f"  rule deeper share {share:.3f}; loops used {[sum(t['depths']) for t in rule][:8]}", flush=True)
        sampled = run("sample", controller=controller, record=True)
        x = torch.cat([t["decisions"][0] for t in sampled])
        h = torch.cat([t["decisions"][1] for t in sampled])
        go = torch.cat([t["decisions"][2] for t in sampled])
        with torch.no_grad():
            p = torch.sigmoid(controller(x, h))
        deeper = sum(sum(d > 2 for d in t["depths"]) for t in sampled) / sum(len(t["depths"]) for t in sampled)
        taken = torch.where(go, p, 1 - p)
        # the recorded decisions must explain the depths: one free "yes" per extra loop (forced ones are "no")
        extra = sum(sum(d - 2 for d in t["depths"]) for t in sampled)
        print(f"  sampled: deeper share {deeper:.3f}, {len(go)} free decisions, mean p of the taken action "
              f"{taken.mean():.3f}, decisions with 0.05 < p < 0.95: {int(((p > 0.05) & (p < 0.95)).sum())}, "
              f"yes {int(go.sum())} = extra loops {extra}", flush=True)
        good &= int(go.sum()) == extra
        # at its start the controller, deciding greedily, is the rule: same decisions on the same features
        first = x[:, 1] > 0
        rule_says = torch.where(first, x[:, 3] > math.log(THRESHOLD), torch.ones_like(first))
        agree = ((p > 0.5) == rule_says) | (first & ((x[:, 3] - math.log(THRESHOLD)).abs() < 1e-5))
        print(f"  controller at its start (greedy) vs rule on the same features: {int(agree.sum())}/{len(agree)} agree",
              flush=True)
        good &= bool(agree.all())
        consistent = all(set(t["depths"]) <= {2, 3, 4} and sum(t["depths"]) <= b for t in sampled)
        good &= consistent
        found = answers(model, prompts, rule, suffix)
        print(f"  answers of the rule traces: {found[:6]}", flush=True)
    print("check passed" if good else "check FAILED", flush=True)
    raise SystemExit(not good)


def report(args):
    from experiments.ouro_depth_length_report import interval, mean

    rows = {}
    for path in args.files:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            group = path.parent.name
            rows.setdefault((group, r["budget"]), {})[r["key"]] = r
    out = {"accuracy": {}, "differences": {}}
    budgets = sorted({b for _, b in rows})
    for b in budgets:
        groups = [g for g in args.groups if (g, b) in rows]
        common = set.intersection(*(set(rows[(g, b)]) for g in groups))
        names = sorted({k.rsplit("/", 1)[0] for k in common})
        per = {}
        print(f"\n== budget {b}: {len(names)} questions, {len(common)} traces per group")
        for g in groups:
            data = rows[(g, b)]
            by = {}
            for k in common:
                by.setdefault(k.rsplit("/", 1)[0], []).append(data[k])
            per[g] = [mean(r["correct"] for r in by[n]) for n in names]
            tokens = mean(data[k]["tokens"] for k in common)
            loops = mean(data[k]["loops"] for k in common)
            counts = [sum(data[k]["depth counts"][i] for k in common) for i in range(3)]
            extra = (counts[1] + 2 * counts[2]) / max(sum(counts), 1)
            ended = mean(data[k]["natural"] for k in common)
            out["accuracy"][f"{b}/{g}"] = {"accuracy": mean(per[g]), "tokens": tokens, "loops": loops,
                                          "depth shares": [c / max(sum(counts), 1) for c in counts],
                                          "extra loops per token": extra, "ended": ended}
            print(f"{g:>10s}: {100 * mean(per[g]):.1f}%  {tokens:.0f} tokens, {loops:.0f} loops, depth 2/3/4 "
                  f"{[round(c / max(sum(counts), 1), 3) for c in counts]}, ended {ended:.2f}")
        for a in groups:
            for c in groups:
                if a < c:
                    diff = [x - y for x, y in zip(per[a], per[c])]
                    low, high = interval(diff)
                    out["differences"][f"{b}/{a}-{c}"] = [mean(diff), low, high]
                    print(f"  {a} minus {c}: {100 * mean(diff):+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


def pick(args):
    """Questions the RL model got right in some but not all tries (ouro_vllm.py output, one cut)."""
    from experiments.ouro_depth_length_report import same

    for budget, folder in zip(args.budgets, args.runs):
        questions = {q["id"]: q for q in json.loads(args.questions[0].read_text())}
        right = {}
        for line in (folder / "answer.jsonl").read_text().splitlines():
            r = json.loads(line)
            name = r["key"].split("/")[0]
            right.setdefault(name, []).append(same(r["answer"], questions[name]["target"]))
        mixed = [questions[n] for n, v in right.items() if 0 < sum(v) < len(v)]
        random.Random(budget).shuffle(mixed)
        counts = [sum(v) for v in right.values()]
        print(budget, len(right), "questions; right in k of 8:", [counts.count(k) for k in range(9)], "->", len(mixed))
        (args.out / f"train-{budget}.json").write_text(json.dumps(mixed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "check", "eval", "report", "pick", "gates"])
    parser.add_argument("--model")
    parser.add_argument("--work", type=Path, help="unused, for the shared sbatch script")
    parser.add_argument("--questions", type=Path, nargs="+", help="train: one file per budget; else one file")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 2048], help="loops")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--group", choices=["2", "3", "rule", "rand", "ctrl", "gate"], default="ctrl")
    parser.add_argument("--plain-prompt", action="store_true", help="eval: do not state the budget (original model)")
    parser.add_argument("--answer-depth", type=int, default=BASE, help="eval: loops for the final answer")
    parser.add_argument("--controller", type=Path, help="eval: saved step file; none = the controller at its start")
    parser.add_argument("--share", type=float, default=0.15, help="rand: chance of 4 loops")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="rule: entropy threshold")
    parser.add_argument("--quantile", type=float, default=0.5, help="gate: cumulative exit probability to stop at")
    parser.add_argument("--deep", type=int, choices=[3, 4], default=DEEP, help="rule, rand: loops of a chosen token")
    parser.add_argument("--part", type=int, nargs=2, default=(0, 0))
    parser.add_argument("--save-depths", action="store_true", help="eval: also write prompt, tokens and depths per trace")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, help="eval: also stop the reasoning after this many tokens")
    parser.add_argument("--group-size", dest="group_size", type=int, default=8)
    parser.add_argument("--questions-per-gpu", type=int, nargs="+", default=[16, 8], help="train: per budget")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--first-step", type=int, default=0)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-linear", type=float, default=1e-2)
    parser.add_argument("--memory", type=float, default=72, help="GB for keys and values")
    parser.add_argument("--minutes", type=float, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-questions", type=int, default=16)
    parser.add_argument("--files", type=Path, nargs="+", help="report: eval files; the group is the folder name")
    parser.add_argument("--groups", nargs="+", default=["2", "rule", "rand", "ctrl"])
    parser.add_argument("--runs", type=Path, nargs="+", help="pick: ouro_vllm.py output folders, one per budget")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.stage == "train":
        args.group = args.group_size
    {"train": train, "check": check, "eval": evaluate, "report": report, "pick": pick, "gates": gates}[args.stage](args)


if __name__ == "__main__":
    main()
