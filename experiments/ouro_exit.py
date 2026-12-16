#!/usr/bin/env python
"""Per-token loop counts on Ouro-1.4B with the later loops really skipped.

After each loop a policy looks at that token's own readouts and either stops or continues. A token
that stops after loop k is predicted from loop k; where later tokens need its keys and values of
loops k+1..4, they get the ones from loop k. Weights are never changed.

  fit    train the small stopping networks on the fit texts recorded by ouro_depth.py.
  nll    suffix loss on the four test domains, every token using the policy.
  gsm8k  8-shot GSM8K with greedy decoding; the prompt always gets the full loops.
  speed  batch size 1 wall clock, where a stopped token saves the remaining loops.

A policy is full4, fixedK, learnedC (C = loss a further loop must save), topP (stop at top
probability P) or nativeQ (stop when Ouro's own cumulative exit probability passes Q).

The suffix "@2" forbids stopping before loop 2. With the prefix "defer-" a token is still written early, but its missing loops are run later, in one
batch with the next token that goes as deep. Every key and value is then exact: the total work is
that of four loops and what falls is the number of loops run one after another. nll and gsm8k
compute the same result directly (``run``); speed really defers (``decode_deferred``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

LOOPS = 4
COSTS = (0.005, 0.01, 0.02, 0.04, 0.08)
PREFIX, LENGTH = 512, 1024


def features(signals, k):
    """What is known after loop k, one row per token. signals[name] has one entry per loop so far."""
    get = lambda name, first=0: torch.stack(signals[name][first:k], -1).float()
    parts = [get("top").clamp(1e-6, 1 - 1e-6).logit(), get("entropy"), get("gate")]
    if k > 1:
        parts += [get("kl", 1).clamp_min(1e-8).log(), get("change", 1)]
    return torch.cat(parts, -1)


class Stopper(nn.Module):
    """Predicted loss saved by continuing after loop k, net of what the extra loops cost."""

    def __init__(self, k):
        super().__init__()
        width = 3 * k + 2 * (k - 1)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)[..., 0]


def fit(args):
    from experiments.ouro_depth import DOMAINS, FIT

    torch.manual_seed(0)
    record = [torch.load(args.work / f"depth-{domain}.pt") for domain in DOMAINS]
    signals = {name: [torch.cat([r[name][:FIT, :, k].flatten() for r in record]).cuda() for k in range(LOOPS)]
               for name in ("loss", "top", "entropy", "gate", "kl", "change")}
    policies = {}
    for cost in COSTS:
        value, nets = signals["loss"][LOOPS - 1], {}
        for k in range(LOOPS - 1, 0, -1):  # backwards: the later decisions are already fixed
            x, gain = features(signals, k), signals["loss"][k - 1] - value - cost
            net = Stopper(k).cuda()
            net.mean.copy_(x.mean(0))
            net.std.copy_(x.std(0))
            optimizer = torch.optim.AdamW(net.parameters(), 2e-3)
            epochs = 12
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (len(x) // 4096 + 1))
            for _ in range(epochs):
                for rows in torch.randperm(len(x), device=x.device).split(4096):
                    loss = (net(x[rows]) - gain[rows]).square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    schedule.step()
            with torch.no_grad():
                stop = net(x) < 0
            value = torch.where(stop, signals["loss"][k - 1], value + cost)
            nets[k] = net.cpu().state_dict()
            print(f"cost {cost} loop {k}: stops {stop.float().mean():.3f}", flush=True)
        policies[cost] = nets
    torch.save(policies, args.work / "stoppers.pt")


class Policy:
    def __init__(self, name, work):
        self.name, self.loops, self.kind = name, LOOPS, None
        self.defer = name.startswith("defer-")
        name, _, floor = name.removeprefix("defer-").partition("@")
        self.floor = int(floor or 1)
        if name.startswith("fixed"):
            self.loops = int(name[5:])
        elif name != f"full{LOOPS}":
            self.kind = next(kind for kind in ("learned", "top", "native") if name.startswith(kind))
            self.level = float(name[len(self.kind):])
            if self.kind == "learned":
                self.nets = {}
                for k, state in torch.load(work / "stoppers.pt")[self.level].items():
                    self.nets[k] = Stopper(k).cuda()
                    self.nets[k].load_state_dict(state)

    def stop(self, signals, k):
        if k < self.floor:
            return torch.zeros_like(signals["top"][0], dtype=torch.bool)
        if self.kind == "learned":
            return self.nets[k](features(signals, k)) < 0
        if self.kind == "top":
            return signals["top"][k - 1] > self.level
        return 1 - (1 - torch.stack(signals["gate"])).prod(0) > self.level


class SkipCache:
    """Keys and values per loop and layer; tokens that stopped keep those of their last loop."""

    def __init__(self, layers, capacity=None):
        self.layers, self.capacity, self.buffers, self.fresh = layers, capacity, {}, {}
        self.length, self.active = 0, None

    def update(self, keys, values, slot, _=None):
        layer = slot % self.layers
        if slot >= self.layers and self.active is not None:
            old = self.fresh[layer]
            running = self.active[:, None, :, None]
            keys, values = torch.where(running, keys, old[0]), torch.where(running, values, old[1])
        self.fresh[layer] = keys, values
        return (keys, values) if self.capacity is None else self.store(slot, keys, values)

    def store(self, slot, keys, values):
        if slot not in self.buffers:
            shape = (*keys.shape[:2], self.capacity, keys.shape[3])
            self.buffers[slot] = keys.new_empty(shape), values.new_empty(shape)
        end = self.length + keys.shape[2]
        for buffer, new in zip(self.buffers[slot], (keys, values)):
            buffer[:, :, self.length:end] = new
        return tuple(buffer[:, :, :end] for buffer in self.buffers[slot])

    def carry(self, loop):
        """Nobody runs this loop: only copy the keys and values."""
        for layer in range(self.layers):
            self.store(loop * self.layers + layer, *self.fresh[layer])


@torch.no_grad()
def run(model, ids, position, mask, cache, policy, finished=None):
    """Last state per token and the number of loops each token used."""
    body = model.model
    state = body.embed_tokens(ids)
    rotary = body.rotary_emb(state, position)
    active = torch.ones_like(ids, dtype=torch.bool)
    used = torch.zeros_like(ids)
    signals = {name: [] for name in ("top", "entropy", "gate", "kl", "change")}
    before = None
    read = state
    for loop in range(policy.loops):
        if not active.any() and not policy.defer:
            cache.carry(loop)
            continue
        cache.active = active if policy.kind and not policy.defer else None
        new = state
        for layer in body.layers:
            new = layer(new, attention_mask=mask, position_ids=position, past_key_value=cache, use_cache=True,
                        cache_position=None, position_embeddings=rotary, current_ut=loop)
        new = body.norm(new)
        used += active
        if policy.kind and loop < policy.loops - 1:
            logp = model.lm_head(new).float().log_softmax(-1)
            p = logp.exp()
            signals["top"].append(p.amax(-1))
            signals["entropy"].append(-(p * logp).sum(-1))
            signals["gate"].append(body.early_exit_gate(new).float().sigmoid()[..., 0])
            signals["kl"].append(p.new_zeros(p.shape[:2]) if before is None else (p * (logp - before)).sum(-1))
            signals["change"].append((new - state).float().norm(dim=-1) / state.float().norm(dim=-1))
            before = logp
        read = torch.where(active[..., None], new, read)
        state = new if policy.defer else read
        if policy.kind and loop < policy.loops - 1:
            active = active & ~policy.stop(signals, loop + 1)
            if finished is not None:
                active = active & ~finished[:, None]
    return read, used


def nll(args, model, policy):
    """Per domain: suffix loss and top-1 accuracy per text, and mean loops over the suffix."""
    from experiments.ouro_depth import FIT

    out = {}
    for domain, ids in torch.load(args.work / "depth-data.pt").items():
        loss, right, loops = [], [], []
        for x in ids[FIT:].split(4):
            x = x.cuda()
            position = torch.arange(LENGTH, device=x.device)[None]
            state, used = run(model, x, position, None, SkipCache(len(model.model.layers)), policy)
            with torch.no_grad():
                logp = model.lm_head(state[:, PREFIX - 1:-1]).float().log_softmax(-1)
            target = x[:, PREFIX:]
            loss += (-logp.gather(-1, target[..., None])[..., 0]).mean(1).tolist()
            right += (logp.argmax(-1) == target).float().mean(1).tolist()
            loops += used[:, PREFIX - 1:-1].float().mean(1).tolist()
        mean = lambda values: sum(values) / len(values)
        out[domain] = {"loss": mean(loss), "accuracy": mean(right), "loops": mean(loops),
                       "loss_per_text": [round(v, 5) for v in loss]}
    return out


@torch.no_grad()
def decode(model, tokenizer, prompts, limit, stops, batch_size, policy, full, count):
    """Greedy completions. The prompt runs ``full``; ``count`` collects loops used and tokens decoded."""
    outputs = [""] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for begin in range(0, len(order), batch_size):
        rows = order[begin:begin + batch_size]
        encoded = [tokenizer(prompts[i]).input_ids for i in rows]
        width = max(map(len, encoded))
        ids = torch.tensor([[0] * (width - len(e)) + e for e in encoded]).cuda()
        real = torch.tensor([[False] * (width - len(e)) + [True] * len(e) for e in encoded]).cuda()
        position = (real.cumsum(1) - 1).clamp_min(0)
        square = real[:, None, None, :] & torch.ones(width, width, dtype=torch.bool, device=ids.device).tril()
        square = square | torch.eye(width, dtype=torch.bool, device=ids.device)  # padding sees itself
        cache = SkipCache(len(model.model.layers), width + limit)
        state, _ = run(model, ids, position, square, cache, policy if not policy.kind else full)
        cache.length = width
        token = model.lm_head(state[:, -1:]).argmax(-1)
        written, finished = [token], token[:, 0] == tokenizer.eos_token_id
        place = position[:, -1:] + 1
        for step in range(1, limit):
            real = torch.cat([real, torch.ones_like(token, dtype=torch.bool)], 1)
            state, used = run(model, token, place, real[:, None, None, :], cache, policy, finished)
            cache.length += 1
            count["loops"] += used[~finished].sum().item()
            count["tokens"] += (~finished).sum().item()
            token = model.lm_head(state).argmax(-1)
            written.append(token)
            place = place + 1
            finished = finished | (token[:, 0] == tokenizer.eos_token_id)
            if step % 4 == 0:
                texts = tokenizer.batch_decode(torch.cat(written[-16:], 1))
                finished = finished | torch.tensor([any(s in t for s in stops) for t in texts], device=ids.device)
            if finished.all():
                break
        for i, row in zip(rows, torch.cat(written, 1).tolist()):
            if tokenizer.eos_token_id in row:
                row = row[:row.index(tokenizer.eos_token_id)]
            text = tokenizer.decode(row)
            outputs[i] = text[:min([text.find(s) for s in stops if s in text], default=len(text))]
        print(f"{policy.name} {min(begin + batch_size, len(order))}/{len(order)}", flush=True)
    return outputs


def gsm8k(args, model, policy):
    import datasets
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from experiments import eval_generation as generation

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    count, full = {"loops": 0, "tokens": 0}, Policy(f"full{LOOPS}", args.work)
    generation.load_dataset = lambda *_: {split: datasets.Dataset.from_list(
        pq.read_table(next(args.gsm8k.glob(f"{split}-*.parquet"))).to_pylist()) for split in ("train", "test")}
    generation.generate = lambda model, tokenizer, prompts, limit, stops, batch_size: decode(
        model, tokenizer, prompts, limit, stops, batch_size, policy, full, count)
    result = generation.run_gsm8k(model, tokenizer, argparse.Namespace(limit=args.limit, batch_size=args.batch_size))
    return {"accuracy": result["accuracy"], "samples": result["samples"], "loops": count["loops"] / count["tokens"],
            "tokens_per_answer": count["tokens"] / result["samples"],
            "correct": [int(r["correct"]) for r in result["records"]],
            "completions": [r["completion"] for r in result["records"][:20]]}


class DeferCache:
    """Keys and values per loop and layer for one text; every loop may have seen fewer tokens."""

    def __init__(self, layers, capacity):
        self.layers, self.capacity, self.buffers, self.length = layers, capacity, {}, [0] * LOOPS

    def update(self, keys, values, slot, _=None):
        if slot not in self.buffers:
            shape = (*keys.shape[:2], self.capacity, keys.shape[3])
            self.buffers[slot] = keys.new_empty(shape), values.new_empty(shape)
        start = self.length[slot // self.layers]
        end = start + keys.shape[2]
        for buffer, new in zip(self.buffers[slot], (keys, values)):
            buffer[:, :, start:end] = new
        return tuple(buffer[:, :, :end] for buffer in self.buffers[slot])


@torch.no_grad()
def decode_deferred(model, ids, tokens, policy):
    """Greedy tokens, loops run one after another per token, and seconds, for one prompt."""
    body, width = model.model, len(ids)
    cache = DeferCache(len(body.layers), width + tokens)
    position = torch.arange(width + tokens, device=ids.device)[None]

    def step(loop, x, places):
        """Run one loop on the waiting tokens; they directly follow what this loop has seen."""
        start, count = cache.length[loop], x.shape[1]
        mask = None
        if count > 1 and start:
            mask = torch.ones(count, start + count, dtype=torch.bool, device=x.device).tril(start)[None, None]
        rotary = body.rotary_emb(x, places)
        new = x
        for layer in body.layers:
            new = layer(new, attention_mask=mask, position_ids=places, past_key_value=cache, use_cache=True,
                        cache_position=None, position_embeddings=rotary, current_ut=loop)
        cache.length[loop] += count
        return body.norm(new)

    state = body.embed_tokens(ids[None])
    for loop in range(LOOPS):
        state = step(loop, state, position[:, :width])
    token = model.lm_head(state[:, -1:]).argmax(-1)
    written, used, waiting = [token], [], [None] * LOOPS  # waiting[k]: states that still need loop k
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(tokens - 1):
        x = body.embed_tokens(token)
        signals, before = {name: [] for name in ("top", "entropy", "gate", "kl", "change")}, None
        for loop in range(LOOPS):
            batch = x if waiting[loop] is None else torch.cat([waiting[loop], x], 1)
            waiting[loop] = None
            start = cache.length[loop]
            new = step(loop, batch, position[:, start:start + batch.shape[1]])
            if batch.shape[1] > 1 and loop + 1 < LOOPS:  # the older tokens now wait for the next loop
                older = new[:, :-1]
                waiting[loop + 1] = older if waiting[loop + 1] is None else torch.cat([waiting[loop + 1], older], 1)
            last = new[:, -1:]
            logits = model.lm_head(last).float()
            if loop + 1 < LOOPS:
                logp = logits.log_softmax(-1)
                p = logp.exp()
                signals["top"].append(p.amax(-1))
                signals["entropy"].append(-(p * logp).sum(-1))
                signals["gate"].append(body.early_exit_gate(last).float().sigmoid()[..., 0])
                signals["kl"].append(p.new_zeros(1, 1) if before is None else (p * (logp - before)).sum(-1))
                signals["change"].append((last - x).float().norm(dim=-1) / x.float().norm(dim=-1))
                before = logp
            x = last
            if loop + 1 < LOOPS and policy.stop(signals, loop + 1).item():
                waiting[loop + 1] = x if waiting[loop + 1] is None else torch.cat([waiting[loop + 1], x], 1)
                break
        used.append(loop + 1)
        token = logits.argmax(-1)
        written.append(token)
    torch.cuda.synchronize()
    return torch.cat(written, 1)[0], used, time.time() - started


def speed(args, model, policy):
    """Seconds per decoded token over 8 test texts, 512 tokens of prompt and 128 decoded."""
    full, times, loops = Policy(f"full{LOOPS}", args.work), [], []
    same = []
    for number, ids in enumerate(torch.load(args.work / "depth-data.pt")["wiki"][-9:, :PREFIX].cuda()):
        if policy.defer:
            text, used, seconds = decode_deferred(model, ids, 128, policy)
            plain = text[:1].tolist()  # the same policy with everything computed directly
            cache = SkipCache(len(model.model.layers), PREFIX + 128)
            position = torch.arange(PREFIX + 128, device=ids.device)[None]
            run(model, ids[None], position[:, :PREFIX], None, cache, full)
            cache.length = PREFIX
            for n in range(127):
                state, _ = run(model, text[None, n:n + 1], position[:, PREFIX + n:PREFIX + n + 1], None, cache, policy)
                cache.length += 1
                plain.append(model.lm_head(state).argmax(-1).item())
            if number:
                times.append(seconds / 127)
                loops.append(sum(used) / 127)
                same.append(sum(a == b for a, b in zip(plain, text.tolist())) / 128)
            continue
        cache = SkipCache(len(model.model.layers), PREFIX + 128)
        position = torch.arange(PREFIX + 128, device=ids.device)[None]
        state, _ = run(model, ids[None], position[:, :PREFIX], None, cache, policy if not policy.kind else full)
        cache.length = PREFIX
        token = model.lm_head(state[:, -1:]).argmax(-1)
        torch.cuda.synchronize()
        started, total = time.time(), 0
        for n in range(127):
            state, used = run(model, token, position[:, PREFIX + n:PREFIX + n + 1], None, cache, policy)
            cache.length += 1
            token = model.lm_head(state).argmax(-1)
            total += used.item()
        torch.cuda.synchronize()
        if number:  # the first text only warms up
            times.append((time.time() - started) / 127)
            loops.append(total / 127)
    return {"seconds_per_token": sorted(times)[len(times) // 2], "loops": sum(loops) / len(loops),
            **({"agrees_with_direct_computation": sum(same) / len(same)} if same else {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "nll", "gsm8k", "speed"])
    parser.add_argument("policies", nargs="*")
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/ouro-tta"))
    parser.add_argument("--gsm8k", type=Path, help="directory with the GSM8K parquet files")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "fit":
        return fit(args)
    from experiments.ouro_tta import load

    torch.set_float32_matmul_precision("high")
    model = load(args, torch.float32 if args.stage == "nll" else torch.bfloat16)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.policies:
        out = args.output / f"exit-{args.stage}-{name}{f'-{args.limit}' if args.limit else ''}.json"
        if out.exists():
            continue
        started = time.time()
        result = {"nll": nll, "gsm8k": gsm8k, "speed": speed}[args.stage](args, model, Policy(name, args.work))
        out.write_text(json.dumps(result) + "\n")
        show = {k: ({a: b for a, b in v.items() if a != "loss_per_text"} if isinstance(v, dict) else v)
                for k, v in result.items() if k not in ("correct", "completions")}
        print(name, f"{time.time() - started:.0f} s", json.dumps(show), flush=True)


if __name__ == "__main__":
    main()
