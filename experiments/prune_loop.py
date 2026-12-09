#!/usr/bin/env python
"""Training-free pilot: unstructured pruning (Wanda or SparseGPT) followed by looping.

  prepare  (CPU, needs internet) tokenise calibration / validation / test blocks into one file.
  extra    prune every layer at one setting, then search for layers whose second, gated
           pass lowers validation PPL. Single-pass rescaling of the update is the control
           that separates "a second pass helps" from "the update had the wrong size".
  shared   adjacent layers share one stored value on overlapping mask positions, compared
           with plain pruning that stores the same number of values.

Gate form (same as loop/adapters.py): h_out = h_in + g * (layer(h_in) - h_in).
Configurations are selected on WikiText-2 validation and reported on WikiText-2 test.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LOOP_GRID = [(1.0, 0.25), (1.0, 0.5), (0.75, 0.5), (0.5, 0.5)]
CONTROL_GRID = [(0.5, 0.0), (0.75, 0.0), (1.25, 0.0), (1.5, 0.0)]  # single pass, damped or amplified
MIN_GAIN = 0.002  # relative validation-PPL improvement needed to accept another layer


def prepare(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def wiki(split):
        text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"])
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        count = ids.numel() // args.eval_length
        return ids[:count * args.eval_length].reshape(count, args.eval_length)

    c4 = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
                      split="train")
    generator = torch.Generator().manual_seed(0)
    calib = []
    for index in torch.randperm(len(c4), generator=generator).tolist():
        ids = tokenizer(c4[index]["text"], return_tensors="pt").input_ids[0]
        if ids.numel() <= args.calib_length:
            continue
        start = torch.randint(0, ids.numel() - args.calib_length, (1,), generator=generator).item()
        calib.append(ids[start:start + args.calib_length])
        if len(calib) == args.calib_samples:
            break
    data = {"calib": torch.stack(calib), "val": wiki("validation"), "test": wiki("test")}
    args.data.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.data)
    print({name: tuple(value.shape) for name, value in data.items()})


def load(path):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, low_cpu_mem_usage=True)
    return model.eval()


@torch.no_grad()
def perplexity(model, blocks, batch_size=2):
    total, count = 0.0, 0
    for start in range(0, len(blocks), batch_size):
        x = blocks[start:start + batch_size].to(model.device)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                 reduction="sum").item()
        count += x[:, 1:].numel()
    return math.exp(total / count)


class Pass(nn.Module):
    """One execution of a layer that writes ``gate`` times its update."""

    def __init__(self, layer, gate):
        super().__init__()
        self.layer, self.gate = layer, gate

    def forward(self, hidden_states, *args, **kwargs):
        out = self.layer(hidden_states, *args, **kwargs)
        new = out[0] if isinstance(out, tuple) else out
        if self.gate != 1.0:
            base = hidden_states.float()
            new = (base + self.gate * (new.float() - base)).to(new.dtype)
        return (new, *out[1:]) if isinstance(out, tuple) else new


@contextmanager
def schedule(model, plan):
    """plan: list of (physical layer index, gate), executed in order."""
    physical = model.model.layers
    model.model.layers = nn.ModuleList([Pass(physical[i], g) for i, g in plan])
    model.config.num_hidden_layers = len(plan)
    try:
        yield
    finally:
        model.model.layers = physical
        model.config.num_hidden_layers = len(physical)


def layer_plan(depth, loops):
    """loops: {layer: (g1, g2)}; g2 == 0 means a single pass scaled by g1."""
    plan = []
    for layer in range(depth):
        g1, g2 = loops.get(layer, (1.0, 0.0))
        plan.append((layer, g1))
        if g2:
            plan.append((layer, g2))
    return plan


def block_plan(depth, start, length, gate):
    """Layers [start, start + length) run a second time as a block, each update scaled by gate."""
    end = start + length
    return ([(i, 1.0) for i in range(end)] + [(i, gate) for i in range(start, end)]
            + [(i, 1.0) for i in range(end, depth)])


class Stop(Exception):
    pass


def linears(layer):
    return {name: module for name, module in layer.named_modules() if isinstance(module, nn.Linear)}


@torch.no_grad()
def input_norms(model, calib, layers, stop_after=None, batch_size=8, gram=False):
    """L2 norm of every input feature of every linear in ``layers`` over the calibration set.

    With ``gram`` the full X^T X of each linear's input is returned instead.
    """
    stats, hooks = {}, []
    for index in layers:
        for name, module in linears(model.model.layers[index]).items():
            shape = (module.in_features,) * (2 if gram else 1)
            stats[(index, name)] = torch.zeros(shape, device=model.device)

            def hook(_module, inputs, _output, key=(index, name)):
                x = inputs[0].float().reshape(-1, inputs[0].shape[-1])
                stats[key] += x.T @ x if gram else x.pow(2).sum(0)
            hooks.append(module.register_forward_hook(hook))
    if stop_after is not None:
        def stop(*_):
            raise Stop
        hooks.append(model.model.layers[stop_after].register_forward_hook(stop))
    for start in range(0, len(calib), batch_size):
        try:
            model(input_ids=calib[start:start + batch_size].to(model.device), use_cache=False)
        except Stop:
            pass
    for hook in hooks:
        hook.remove()
    return stats if gram else {key: value.sqrt() for key, value in stats.items()}


def keep_mask(score, keep, pattern="unstructured"):
    """Per output row, keep the highest-scoring inputs; ``2:4`` keeps 2 of every 4."""
    if pattern == "2:4":
        groups = score.reshape(score.shape[0], -1, 4)
        mask = torch.zeros_like(groups, dtype=torch.bool)
        mask.scatter_(2, groups.topk(2, dim=2).indices, True)
        return mask.reshape(score.shape)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask.scatter_(1, score.topk(round(keep * score.shape[1]), dim=1).indices, True)
    return mask


@torch.no_grad()
def wanda(model, calib, keep, pattern):
    """Sequential Wanda: each layer is scored on activations from the already-pruned prefix."""
    kept = total = 0
    for index, layer in enumerate(model.model.layers):
        norms = input_norms(model, calib, [index], stop_after=index)
        for name, module in linears(layer).items():
            weight = module.weight
            mask = keep_mask(weight.abs().float() * norms[(index, name)], keep, pattern)
            weight.mul_(mask)
            kept += mask.sum().item()
            total += mask.numel()
    return kept / total


def sparsegpt_weight(w, h, keep, pattern, block=128, damp=0.01):
    """SparseGPT for one weight (out x in) given h = X^T X of its input; returns the new weight.

    Columns are pruned left to right and each pruned value's error is moved onto the
    columns to its right through the inverse Hessian.
    """
    w, h = w.double().clone(), h.double().clone()
    dead = h.diagonal() == 0
    h.diagonal()[dead] = 1
    w[:, dead] = 0
    h.diagonal().add_(damp * h.diagonal().mean())
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    for start in range(0, w.shape[1], block):
        end = min(start + block, w.shape[1])
        w1, hinv1 = w[:, start:end].clone(), hinv[start:end, start:end]
        diag = hinv1.diagonal()
        err = torch.zeros_like(w1)
        if pattern == "2:4":
            prune = torch.zeros_like(w1, dtype=torch.bool)
        else:
            score = w1.pow(2) / diag.pow(2)
            prune = score <= score.flatten().sort().values[int(score.numel() * (1 - keep))]
        for i in range(end - start):
            if pattern == "2:4" and i % 4 == 0:
                score = w1[:, i:i + 4].pow(2) / diag[i:i + 4].pow(2)
                prune.scatter_(1, i + score.topk(2, dim=1, largest=False).indices, True)
            err[:, i] = w1[:, i] * prune[:, i] / diag[i]
            w1[:, i:] -= err[:, i, None] * hinv1[i, i:]
        w[:, start:end] = w1.masked_fill(prune, 0)
        w[:, end:] -= err @ hinv[start:end, end:]
    return w


@torch.no_grad()
def sparsegpt(model, calib, keep, pattern):
    """Sequential SparseGPT, with the same calibration inputs per layer as ``wanda``."""
    kept = total = 0
    for index, layer in enumerate(model.model.layers):
        grams = input_norms(model, calib, [index], stop_after=index, gram=True)
        for name, module in linears(layer).items():
            weight = sparsegpt_weight(module.weight, grams.pop((index, name)), keep, pattern)
            module.weight.copy_(weight.to(module.weight.dtype))
            kept += (weight != 0).sum().item()
            total += weight.numel()
    return kept / total


def run_extra(args):
    data = torch.load(args.data)
    suffix = "" if args.pruner == "wanda" or args.setting == "dense" else f"-{args.pruner}"
    out_path = args.output / f"extra-{args.setting}{suffix}.json"
    model = load(args.model)
    depth = len(model.model.layers)
    result = {"setting": args.setting, "pruner": args.pruner, "depth": depth, "val_blocks": args.val_blocks}
    started = time.time()
    if args.setting != "dense":
        pattern = "2:4" if args.setting == "nm24" else "unstructured"
        keep = 0.5 if pattern == "2:4" else 1 - int(args.setting[1:]) / 100
        prune = {"wanda": wanda, "sparsegpt": sparsegpt}[args.pruner]
        result["kept_fraction"] = prune(model, data["calib"][:args.calib_samples], keep, pattern)
        result["prune_seconds"] = time.time() - started
    step = max(1, len(data["val"]) // args.val_blocks)
    val, test = data["val"][::step][:args.val_blocks], data["test"]
    if args.test_blocks:
        test = test[:args.test_blocks]
    cache = {}

    def evaluate(plan, blocks=val):
        key = (tuple(plan), blocks is val)
        if key not in cache:
            with schedule(model, plan):
                cache[key] = perplexity(model, blocks)
        return cache[key]

    def save():
        result["seconds"] = time.time() - started
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1) + "\n")

    base = evaluate(layer_plan(depth, {}))
    result["val"] = {"base": base}
    print(f"[{args.setting}] val base PPL {base:.4f}", flush=True)
    save()

    # Round 1: every interior layer alone, second pass vs single-pass rescaling.
    candidates = list(range(1, depth - 1))[::args.layer_stride]
    round1 = {}
    for layer in candidates:
        round1[layer] = {f"{g1},{g2}": evaluate(layer_plan(depth, {layer: (g1, g2)}))
                         for g1, g2 in LOOP_GRID + CONTROL_GRID}
        print(f"layer {layer}: " + " ".join(f"{k}={v:.3f}" for k, v in round1[layer].items()),
              flush=True)
    result["val"]["round1"] = round1
    save()

    def greedy(grid):
        """Add layers one at a time while validation PPL improves by MIN_GAIN."""
        best_of = {layer: min(round1[layer][f"{g1},{g2}"] for g1, g2 in grid) for layer in candidates}
        pool = sorted(candidates, key=best_of.get)[:args.pool]
        chosen, current, trace = {}, base, []
        while len(chosen) < args.max_layers:
            trials = {(layer, gates): evaluate(layer_plan(depth, {**chosen, layer: gates}))
                      for layer in pool if layer not in chosen for gates in grid}
            (layer, gates), ppl = min(trials.items(), key=lambda item: item[1])
            if ppl > current * (1 - MIN_GAIN):
                break
            chosen[layer], current = gates, ppl
            trace.append({"layer": layer, "gates": gates, "val": ppl})
            print(f"greedy add layer {layer} gates {gates}: {ppl:.4f}", flush=True)
        return chosen, current, trace

    loops, loop_val, loop_trace = greedy(LOOP_GRID)
    controls, control_val, control_trace = greedy(CONTROL_GRID)
    result["val"]["loop"] = {"trace": loop_trace, "ppl": loop_val}
    result["val"]["control"] = {"trace": control_trace, "ppl": control_val}
    save()

    blocks = {}
    for length in (4, 8, 12):
        for start in range(4, depth - 2 - length + 1, 4):
            for gate in (0.25, 0.5, 1.0):
                blocks[(start, length, gate)] = evaluate(block_plan(depth, start, length, gate))
        print(f"block length {length} done", flush=True)
    block = min(blocks, key=blocks.get)
    result["val"]["block"] = {f"{s},{l},{g}": v for (s, l, g), v in blocks.items()}
    result["val"]["best_block"] = {"start": block[0], "length": block[1], "gate": block[2],
                                   "ppl": blocks[block]}
    save()

    result["test"] = {
        "base": evaluate(layer_plan(depth, {}), test),
        "loop": evaluate(layer_plan(depth, loops), test),
        "control": evaluate(layer_plan(depth, controls), test),
        "direct_loop": evaluate(layer_plan(depth, {layer: (1.0, 1.0) for layer in loops}), test),
        "block": evaluate(block_plan(depth, *block), test),
    }
    print(json.dumps(result["test"]), flush=True)
    save()


@torch.no_grad()
def run_shared(args):
    data = torch.load(args.data)
    model = load(args.model)
    depth = len(model.model.layers)
    test = data["test"][:args.test_blocks] if args.test_blocks else data["test"]
    keep = 0.5
    norms = input_norms(model, data["calib"][:args.calib_samples], range(depth))
    original = {(index, name): module.weight.detach().cpu().clone()
                for index in range(depth) for name, module in linears(model.model.layers[index]).items()}
    pairs = [(a, a + 1) for a in range(2, depth - 2, 2)]
    paired = {layer for pair in pairs for layer in pair}
    result = {"keep_per_pass": keep, "pairs": pairs, "dense": perplexity(model, test), "runs": []}

    def weight(index, name):
        return original[(index, name)].to(model.device).float()

    def assign(index, name, value):
        module = linears(model.model.layers[index])[name]
        module.weight.copy_(value.to(module.weight.dtype))

    def prune(index, fraction):
        for name in linears(model.model.layers[index]):
            w = weight(index, name)
            assign(index, name, w * keep_mask(w.abs() * norms[(index, name)], fraction))

    for overlap in args.overlaps:
        stored = keep * (2 - overlap) / 2  # stored values per layer, as a fraction of dense
        for layer in range(depth):
            prune(layer, stored if layer in paired else keep)
        plain = perplexity(model, test)
        for a, b in pairs:
            for name in linears(model.model.layers[a]):
                wa, wb, na, nb = weight(a, name), weight(b, name), norms[(a, name)], norms[(b, name)]
                width = wa.shape[1]
                shared_count = round(overlap * keep * width)
                private_count = round(keep * width) - shared_count
                # Sharing the mean keeps min(|a|, |b|) of each weight when signs agree.
                agree = torch.where(wa.sign() == wb.sign(), 1.0, -1.0)
                gain = agree * torch.minimum(wa.abs(), wb.abs()) * (na + nb)
                shared = torch.zeros_like(wa, dtype=torch.bool)
                if shared_count:
                    shared.scatter_(1, gain.topk(shared_count, dim=1).indices, True)
                own_a = torch.zeros_like(shared)
                own_a.scatter_(1, (wa.abs() * na).masked_fill(shared, -1).topk(private_count, dim=1).indices, True)
                own_b = torch.zeros_like(shared)
                own_b.scatter_(1, (wb.abs() * nb).masked_fill(shared, -1).topk(private_count, dim=1).indices, True)
                mean = (wa + wb) / 2
                assign(a, name, mean * shared + wa * own_a)
                assign(b, name, mean * shared + wb * own_b)
        run = {"overlap": overlap, "stored_fraction": stored, "plain_pruning": plain,
               "shared": perplexity(model, test)}
        result["runs"].append(run)
        print(json.dumps(run), flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "shared.json").write_text(json.dumps(result, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "extra", "shared"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/prune-loop"))
    parser.add_argument("--setting", default="dense", help="dense, u50, u60, u70 or nm24")
    parser.add_argument("--pruner", choices=["wanda", "sparsegpt"], default="wanda")
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-length", type=int, default=1024)
    parser.add_argument("--eval-length", type=int, default=2048)
    parser.add_argument("--val-blocks", type=int, default=16)
    parser.add_argument("--test-blocks", type=int, default=0, help="0 = all")
    parser.add_argument("--layer-stride", type=int, default=1)
    parser.add_argument("--pool", type=int, default=8)
    parser.add_argument("--max-layers", type=int, default=6)
    parser.add_argument("--overlaps", type=float, nargs="*", default=[0.0, 0.4, 0.7])
    args = parser.parse_args()
    {"prepare": prepare, "extra": run_extra, "shared": run_shared}[args.mode](args)


if __name__ == "__main__":
    main()
