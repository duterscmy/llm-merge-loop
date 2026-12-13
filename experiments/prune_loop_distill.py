#!/usr/bin/env python
"""Distil a pruned model, with or without a looped schedule, from the dense teacher.

  prepare  (CPU, needs internet) pack C4 documents, or a mix of sources, into fixed-length
           training blocks.
  train    masked fine-tuning of every pruned linear weight, so the sparsity pattern is kept,
           plus per-channel gates on the looped passes when a schedule is given.
           With --pass-rank every pass of a looped layer also gets its own low-rank update on
           each linear and its own copy of the two layer norms, so the passes can differ.
           --adapt-layers gives the same extras to layers that run once (the control).
           With --checkpoint and --time-budget a run can be split over several short jobs.

The loss is the forward KL from the teacher's next-token distribution. The student keeps
float32 master weights spread over all GPUs and runs under bfloat16 autocast; the frozen
teacher shares the last GPU. Embeddings, norms and the output head stay frozen.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from experiments.prune_loop import layer_plan, linears, perplexity

PROCESS_START = time.time()


SOURCES = {  # name: (dataset, file, text of a row; None skips the row)
    "c4": ("allenai/c4", "en/c4-train.00000-of-01024.json.gz", lambda row: row["text"]),
    "web-edu": ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet", lambda row: row["text"]),
    "math-web": ("open-web-math/open-web-math", "data/train-00000-of-00114-5a023365406cb9c4.parquet",
                 lambda row: row["text"]),
    # The GSM8K rows are that benchmark's training split; leave them out so the mix stays generic.
    "math-solutions": ("AI-MO/NuminaMath-CoT", "data/train-00000-of-00005.parquet",
                       lambda row: None if row["source"] == "gsm8k" else f"{row['problem']}\n\n{row['solution']}"),
    "papers": ("neuralwork/arxiver", "data/train.parquet", lambda row: row["markdown"]),
    "code": ("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", lambda row: row["content"]),
}
EVAL_SETS = [("openai/gsm8k", "main", "test"), ("openai/openai_humaneval", None, "test"),
             ("allenai/ai2_arc", "ARC-Easy", "test"), ("allenai/ai2_arc", "ARC-Challenge", "test"),
             ("allenai/openbookqa", "main", "test"), ("Rowan/hellaswag", None, "validation"),
             ("lighteval/piqa", None, "validation"), ("allenai/winogrande", "winogrande_xl", "validation"),
             ("wikitext", "wikitext-2-raw-v1", "validation"), ("wikitext", "wikitext-2-raw-v1", "test")]
NGRAM = 13


def ngrams(text):
    words = re.findall(r"\w+", text.lower())
    return (hash(tuple(words[i:i + NGRAM])) for i in range(len(words) - NGRAM + 1))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def evaluation_ngrams():
    """Hashes of every 13-word window in the evaluation sets, to keep them out of the training data."""
    from datasets import load_dataset

    banned = set()
    for path, name, split in EVAL_SETS:
        for row in load_dataset(path, name, split=split):
            for text in strings(row):
                banned.update(ngrams(text))
    return banned


def pack(tokenizer, source, count, length, max_document, banned):
    """Fill ``count`` blocks with documents of one source, each followed by the end-of-text token."""
    from datasets import load_dataset

    dataset, file, text_of = SOURCES[source]
    documents, tokens, dropped = [], 0, 0
    for row in load_dataset(dataset, data_files={"train": file}, split="train", streaming=True):
        text = text_of(row)
        if not text:
            continue
        if banned and any(gram in banned for gram in ngrams(text)):
            dropped += 1
            continue
        ids = tokenizer(text).input_ids
        if max_document:
            ids = ids[:max_document - 1]
        documents.append(torch.tensor(ids + [tokenizer.eos_token_id], dtype=torch.int32))
        tokens += len(ids) + 1
        if tokens >= count * length:
            break
    if tokens < count * length:
        raise SystemExit(f"{source}: only {tokens} tokens, {count * length} needed")
    return torch.cat(documents)[:count * length].reshape(count, length), \
        {"blocks": count, "documents": len(documents), "dropped_for_overlap": dropped}


def prepare(args):
    """Without --mix: C4 only, whole documents, as in the first runs. With --mix: several
    sources by token share, documents capped in length and screened against the evaluation sets."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    shares = {name: float(share) for name, share in (item.split(":") for item in args.mix.split(","))} \
        if args.mix else {"c4": 1.0}
    banned = evaluation_ngrams() if args.mix else set()
    counts = {name: round(args.blocks * share / sum(shares.values())) for name, share in shares.items()}
    counts[next(iter(counts))] += args.blocks - sum(counts.values())
    parts, report = [], {}
    for name, count in counts.items():
        blocks, report[name] = pack(tokenizer, name, count, args.length,
                                    args.max_document if args.mix else 0, banned)
        parts.append(blocks)
        print(name, report[name], flush=True)
    args.train_data.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(parts), args.train_data)
    if args.mix:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"data-{args.tag}.json").write_text(json.dumps(
            {"mix": args.mix, "length": args.length, "max_document": args.max_document,
             "sources": {name: {"dataset": SOURCES[name][0], "file": SOURCES[name][1], **report[name]}
                         for name in counts}}, indent=1) + "\n")
    print(tuple(torch.cat(parts).shape), flush=True)


NORMS = ("input_layernorm", "post_attention_layernorm")


class PassLinear(nn.Module):
    """A linear whose output gets a low-rank update chosen by the pass that is running."""

    def __init__(self, base, passes, rank):
        super().__init__()
        self.base, self.active = base, 0
        device = base.weight.device
        self.down = nn.ParameterList(
            torch.randn(rank, base.in_features, device=device) / math.sqrt(base.in_features)
            for _ in range(passes))
        self.up = nn.ParameterList(torch.zeros(base.out_features, rank, device=device) for _ in range(passes))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.down[self.active]), self.up[self.active])


def add_pass_linears(layer, passes, rank):
    for name, module in linears(layer).items():
        parent, _, leaf = name.rpartition(".")
        setattr(layer.get_submodule(parent), leaf, PassLinear(module, passes, rank))


class GatedPass(nn.Module):
    """One pass of a layer: h_out = h_in + gate * (layer(h_in) - h_in), gate per channel.

    ``gate`` None leaves the layer's output as it is. With ``own`` the pass switches the
    layer to its own low-rank updates (index ``slot``) and its own layer norms before running.
    """

    def __init__(self, layer, gate, position, slot=0, own=False):
        super().__init__()
        self.layer, self.position, self.slot = layer, position, slot
        weight = next(layer.parameters())
        self.gate = None if gate is None else nn.Parameter(
            torch.full((weight.shape[-1],), float(gate), device=weight.device))
        self.norms = nn.ModuleDict({name: copy.deepcopy(getattr(layer, name)).float().requires_grad_(True)
                                    for name in NORMS} if own else {})
        self.switched = [module for module in layer.modules() if isinstance(module, PassLinear)]

    def forward(self, hidden_states, *args, **kwargs):
        self.layer.self_attn.layer_idx = self.position
        for name, norm in self.norms.items():
            setattr(self.layer, name, norm)
        for module in self.switched:
            module.active = self.slot
        out = self.layer(hidden_states, *args, **kwargs)
        if self.gate is None:
            return out
        base = hidden_states.to(out[0].device)
        return (base + self.gate.to(out[0].dtype) * (out[0] - base), *out[1:])


@torch.no_grad()
def unfold(module):
    """A plain copy of the layer as one GatedPass runs it: low-rank update merged, own norms."""
    for name, norm in module.norms.items():
        setattr(module.layer, name, norm)
    layer = copy.deepcopy(module.layer)
    for name, switched in [(n, m) for n, m in layer.named_modules() if isinstance(m, PassLinear)]:
        base = switched.base
        merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None,
                           device=base.weight.device)
        merged.weight.copy_(base.weight.float() + switched.up[module.slot].float()
                            @ switched.down[module.slot].float())
        if base.bias is not None:
            merged.bias.copy_(base.bias)
        parent, _, leaf = name.rpartition(".")
        setattr(layer.get_submodule(parent), leaf, merged)
    return layer.to("cpu", torch.bfloat16).requires_grad_(False)


MOMENTS = ("exp_avg", "exp_avg_sq")


def total(tensors):
    return sum(tensor.double().sum().item() for tensor in tensors)


def save_checkpoint(path, step, weights, masks, others, optimizer, scheduler, result):
    """Write what a later process needs to continue: the kept entries of every pruned weight and
    of its two Adam moments (pruned entries are zero in all three), the small extra parameters
    with their optimizer state, the schedule and the results so far. state.pt goes last and
    marks the checkpoint as complete."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "state.pt").unlink(missing_ok=True)
    torch.save([weight.data[mask].cpu() for weight, mask in zip(weights, masks)], path / "weights.pt")
    sums = {"weights": total(weights)}
    for key in MOMENTS:
        moments = [optimizer.state[weight][key] for weight in weights]
        torch.save([moment[mask].cpu() for moment, mask in zip(moments, masks)], path / f"{key}.pt")
        sums[key] = total(moments)
    torch.save({"step": step, "adam_step": optimizer.state[weights[0]]["step"], "sums": sums,
                "others": [(param.data.cpu(), {key: value.cpu() if torch.is_tensor(value) else value
                                               for key, value in optimizer.state[param].items()})
                           for param in others],
                "scheduler": scheduler.state_dict(), "result": result}, path / "state.pt")


def load_checkpoint(path, weights, masks, others, optimizer, scheduler):
    state = torch.load(path / "state.pt", map_location="cpu")
    for key in ("weights", *MOMENTS):
        restored = []
        for weight, mask, values in zip(weights, masks, torch.load(path / f"{key}.pt", map_location="cpu")):
            if key == "weights":
                weight.data[mask] = values.to(weight.device)
                restored.append(weight.data)
            else:
                full = torch.zeros_like(weight.data)
                full[mask] = values.to(weight.device)
                optimizer.state[weight][key] = full
                optimizer.state[weight]["step"] = state["adam_step"].clone()
                restored.append(full)
        if not math.isclose(total(restored), state["sums"][key], rel_tol=1e-6):
            raise SystemExit(f"checkpoint {key} do not match what was saved")
    for param, (data, moments) in zip(others, state["others"]):
        param.data.copy_(data)
        optimizer.state[param] = {key: value.to(param.device) if torch.is_tensor(value) and value.dim() else value
                                  for key, value in moments.items()}
    scheduler.load_state_dict(state["scheduler"])
    for group, rate in zip(optimizer.param_groups, scheduler.get_last_lr()):
        group["lr"] = rate
    return state["step"], state["result"]


def train(args):
    if args.checkpoint and (args.checkpoint / "done").exists():
        print("training already finished", flush=True)
        return
    from transformers import AutoModelForCausalLM

    data = torch.load(args.data)
    blocks = torch.load(args.train_data)
    steps = min(args.steps, len(blocks) // args.batch_size)
    split = [int(n) for n in args.layers_per_gpu.split(",")]
    devices = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 0, "lm_head": 0}
    devices.update({f"model.layers.{index}": gpu for index, gpu in
                    enumerate(g for g, n in enumerate(split) for _ in range(n))})
    student = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
                                                   device_map=devices).requires_grad_(False)
    teacher = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                   device_map={"": len(split) - 1}).eval().requires_grad_(False)
    physical = student.model.layers
    depth = len(physical)

    numbers = lambda text: {int(n) for n in text.split(",")} if text else set()
    dropped, repeated = numbers(args.drop_layers), numbers(args.loop_layers)
    if dropped & repeated:
        raise SystemExit("a layer cannot be both dropped and looped")
    weights, masks = [], []
    for index, layer in enumerate(physical):
        if index in dropped:
            continue
        for module in linears(layer).values():
            module.weight.data = module.weight.data.float()
            module.weight.requires_grad_(True)
            weights.append(module.weight)
            masks.append(module.weight.data != 0)
    kept = sum(mask.sum().item() for mask in masks) / sum(mask.numel() for mask in masks)

    if args.plan:
        plan = [tuple(item) for item in json.loads(args.plan.read_text())["plan"]]
    else:  # dropped layers never run; looped layers run twice in a row
        first_gate, second_gate = (float(g) for g in args.loop_gates.split(","))
        plan = [(layer, gate) for layer in range(depth) if layer not in dropped
                for gate in ((first_gate, second_gate) if layer in repeated else (1.0,))]
    looped = {layer for layer, _ in plan if sum(index == layer for index, _ in plan) > 1}
    adapted = {int(n) for n in args.adapt_layers.split(",")} if args.adapt_layers \
        else (looped if args.pass_rank else set())
    count = {layer: sum(index == layer for index, _ in plan) for layer in adapted}
    for layer in adapted:
        add_pass_linears(physical[layer], count[layer], args.pass_rank)
    partner = dict(zip(sorted(repeated), sorted(dropped))) if args.fold else {}
    if args.fold and (len(repeated) != len(dropped) or not repeated <= adapted):
        raise SystemExit("--fold needs --pass-rank and as many looped layers as dropped ones")
    captured = []
    with torch.no_grad():  # the second pass starts as a low-rank picture of the layer it replaces
        for layer, gone in partner.items():
            for name, module in physical[layer].named_modules():
                if not isinstance(module, PassLinear):
                    continue
                base = module.base.weight
                diff = physical[gone].get_submodule(name).weight.to(base.device).float() - base.float()
                u, s, vh = torch.linalg.svd(diff, full_matrices=False)
                root = s[:args.pass_rank].sqrt()
                module.up[1].copy_(u[:, :args.pass_rank] * root)
                module.down[1].copy_(root[:, None] * vh[:args.pass_rank])
                captured.append((s[:args.pass_rank].square().sum() / s.square().sum()).item())
    if captured:
        print(f"fold: rank {args.pass_rank} keeps {sum(captured) / len(captured):.3f} of the squared "
              f"difference on average (min {min(captured):.3f}, max {max(captured):.3f})", flush=True)
    passes, seen = [], {}
    for position, (layer, gate) in enumerate(plan):
        if layer in looped or layer in adapted:
            passes.append(GatedPass(physical[layer], gate if layer in looped else None, position,
                                    seen.get(layer, 0), layer in adapted))
            if layer in partner and seen.get(layer, 0) == 1:
                for name, norm in passes[-1].norms.items():
                    norm.load_state_dict(getattr(physical[partner[layer]], name).state_dict())
            seen[layer] = seen.get(layer, 0) + 1
        else:
            passes.append(physical[layer])
    gated = [module for module in passes if isinstance(module, GatedPass) and module.gate is not None]
    gates = [module.gate for module in gated]
    extras = [p for module in passes if isinstance(module, GatedPass) for p in module.norms.parameters()]
    extras += [p for layer in adapted for module in physical[layer].modules()
               if isinstance(module, PassLinear) for p in (*module.down, *module.up)]
    student.model.layers = nn.ModuleList(passes)
    student.config.num_hidden_layers = len(plan)

    groups = [{"params": weights, "lr": args.lr}]
    if gates:
        groups.append({"params": gates, "lr": args.gate_lr})
    if extras:
        groups.append({"params": extras, "lr": args.adapter_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / args.warmup, 0.5 * (1 + math.cos(math.pi * step / steps))))

    val_step = max(1, len(data["val"]) // args.val_blocks)
    val = data["val"][::val_step][:args.val_blocks]

    def evaluate(eval_blocks):
        student.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return perplexity(student, eval_blocks)

    result = {"weights": str(args.weights), "plan": plan, "steps": steps, "batch_size": args.batch_size,
              "tokens": steps * args.batch_size * blocks.shape[1], "lr": args.lr, "gate_lr": args.gate_lr,
              "kept_fraction": kept, "trainable": sum(w.numel() for w in weights),
              "gate_parameters": sum(g.numel() for g in gates), "pass_rank": args.pass_rank,
              "adapted_layers": sorted(adapted), "adapter_lr": args.adapter_lr,
              "adapter_parameters": sum(p.numel() for p in extras), "curve": []}
    out_path = args.output / f"distill-{args.tag}.json"

    first, spent = 0, 0.0
    if args.checkpoint and (args.checkpoint / "state.pt").exists():
        loading = time.time()
        first, result = load_checkpoint(args.checkpoint, weights, masks, gates + extras, optimizer, scheduler)
        spent = result["seconds"]
        print(f"[{args.tag}] resumed at step {first}, learning rate {scheduler.get_last_lr()[0]:.3e}, "
              f"loaded in {time.time() - loading:.0f} s", flush=True)

    def save():
        result["seconds"] = spent + time.time() - started
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1) + "\n")

    started = time.time()
    if not first:
        result["curve"].append({"step": 0, "val": evaluate(val)})
        print(f"[{args.tag}] kept {kept:.4f} passes {len(plan)} gates {len(gates)} "
              f"adapter parameters {result['adapter_parameters']} "
              f"val PPL {result['curve'][0]['val']:.4f}", flush=True)
    order = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(args.seed))
    running, window = 0.0, time.time()
    for step in range(first, steps):
        student.train()
        x = blocks[order[step * args.batch_size:(step + 1) * args.batch_size]].long()
        with torch.no_grad():
            target = teacher(input_ids=x.to(teacher.device), use_cache=False).logits
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student(input_ids=x.to(0), use_cache=False).logits
        loss = F.kl_div(F.log_softmax(logits.float(), -1), F.log_softmax(target.to(logits.device).float(), -1),
                        log_target=True, reduction="sum") / x.numel()
        loss.backward()
        del logits, target
        for weight, mask in zip(weights, masks):
            weight.grad.mul_(mask)  # pruned positions see zero gradients, so Adam never moves them
        norm = torch.nn.utils.clip_grad_norm_(weights + gates + extras, args.max_grad_norm)
        if not torch.isfinite(norm) or not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss or gradient at step {step + 1}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running += loss.item()
        if (step + 1) % args.log_every == 0:
            print(f"step {step + 1}/{steps} kl {running / args.log_every:.4f} grad {norm.item():.3f} "
                  f"{(time.time() - window) / args.log_every:.2f} s/step", flush=True)
            running, window = 0.0, time.time()
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            result["curve"].append({"step": step + 1, "val": evaluate(val)})
            print(f"step {step + 1} val PPL {result['curve'][-1]['val']:.4f}", flush=True)
            save()
            window = time.time()
        done = step + 1 - first
        if args.checkpoint and step + 1 < steps and (step + 1) % args.log_every == 0 and (
                0 < args.stop_after <= done or 0 < args.time_budget * 60 < time.time() - PROCESS_START):
            saving = time.time()
            save()
            save_checkpoint(args.checkpoint, step + 1, weights, masks, gates + extras, optimizer, scheduler, result)
            print(f"checkpoint at step {step + 1} written in {time.time() - saving:.0f} s", flush=True)
            return

    test = data["test"][:args.test_blocks] if args.test_blocks else data["test"]
    result["test"] = evaluate(test)
    result["kept_fraction_after"] = sum((w != 0).sum().item() for w in weights) / sum(w.numel() for w in weights)
    result["gates"] = [{"position": module.position, "mean": module.gate.mean().item(),
                        "min": module.gate.min().item(), "max": module.gate.max().item()}
                       for module in gated]
    print(f"test PPL {result['test']:.4f} kept {result['kept_fraction_after']:.4f}", flush=True)
    save()
    if args.save_weights:
        trained = [(layer, module.gate.detach().float().cpu() if isinstance(module, GatedPass) else gate)
                   for (layer, gate), module in zip(plan, passes)]
        for weight in weights:
            weight.requires_grad_(False)
        if adapted:  # one stored layer per pass, with that pass's low-rank update and norms folded in
            layers = [unfold(module) if layer in adapted else physical[layer]
                      for (layer, _), module in zip(plan, passes)]
            trained = [(position, gate) for position, (_, gate) in enumerate(trained)]
        else:
            layers = physical
        for weight in weights:
            weight.data = weight.data.to(torch.bfloat16)
        student.model.layers = nn.ModuleList(layers)
        student.config.num_hidden_layers = len(layers)
        student.save_pretrained(args.save_weights)
        torch.save(trained, args.save_weights / "schedule.pt")
        print("saved", args.save_weights, flush=True)
    if args.checkpoint:
        args.checkpoint.mkdir(parents=True, exist_ok=True)
        (args.checkpoint / "done").touch()
        for name in ("weights", *MOMENTS, "state"):
            (args.checkpoint / f"{name}.pt").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "train"])
    parser.add_argument("--model", required=True, help="dense teacher (and tokenizer)")
    parser.add_argument("--data", type=Path, required=True, help="blocks.pt with val and test")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=24000, help="prepare: training blocks")
    parser.add_argument("--length", type=int, default=512, help="prepare: tokens per block")
    parser.add_argument("--mix", help="prepare: sources and token shares, e.g. c4:15,code:15 "
                                      f"(from {', '.join(SOURCES)}); needs --tag")
    parser.add_argument("--max-document", type=int, default=2048, help="prepare with --mix: tokens kept per document")
    parser.add_argument("--weights", type=Path, help="pruned student")
    parser.add_argument("--plan", type=Path, help="extra-*.json whose looped schedule to train")
    parser.add_argument("--drop-layers", help="layers to leave out, e.g. 9,11,13 (without --plan)")
    parser.add_argument("--loop-layers", help="layers to run twice in a row (without --plan)")
    parser.add_argument("--loop-gates", default="1,1", help="starting gates of the two passes of --loop-layers; "
                        "a second gate of 0 starts the model exactly as it is without the loop")
    parser.add_argument("--fold", action="store_true", help="with --drop-layers, --loop-layers and --pass-rank: "
                        "start each looped layer's second pass from the dropped layer paired with it")
    parser.add_argument("--tag")
    parser.add_argument("--output", type=Path, default=Path("results/prune-loop"))
    parser.add_argument("--save-weights", type=Path)
    parser.add_argument("--layers-per-gpu", default="8,10,10,8")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--gate-lr", type=float, default=1e-3)
    parser.add_argument("--pass-rank", type=int, default=0, help="rank of each pass's own low-rank update")
    parser.add_argument("--adapt-layers", help="layers that get the per-pass extras (default: looped layers)")
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint", type=Path, help="directory to resume from and to stop into")
    parser.add_argument("--time-budget", type=float, default=0, help="minutes after which to checkpoint and exit")
    parser.add_argument("--stop-after", type=int, default=0, help="steps after which to checkpoint and exit")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--val-blocks", type=int, default=16)
    parser.add_argument("--test-blocks", type=int, default=0, help="0 = all")
    args = parser.parse_args()
    {"prepare": prepare, "train": train}[args.mode](args)


if __name__ == "__main__":
    main()
