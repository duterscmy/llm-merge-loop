#!/usr/bin/env python
"""Distil a pruned model, with or without a looped schedule, from the dense teacher.

  prepare  (CPU, needs internet) pack C4 documents into fixed-length training blocks.
  train    masked fine-tuning of every pruned linear weight, so the sparsity pattern is kept,
           plus per-channel gates on the looped passes when a schedule is given.
           With --pass-rank every pass of a looped layer also gets its own low-rank update on
           each linear and its own copy of the two layer norms, so the passes can differ.
           --adapt-layers gives the same extras to layers that run once (the control).

The loss is the forward KL from the teacher's next-token distribution. The student keeps
float32 master weights spread over all GPUs and runs under bfloat16 autocast; the frozen
teacher shares the last GPU. Embeddings, norms and the output head stay frozen.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from experiments.prune_loop import layer_plan, linears, perplexity


def prepare(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    c4 = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
                      split="train")
    need, documents, count = args.blocks * args.length, [], 0
    for start in range(0, len(c4), 1000):
        for ids in tokenizer(c4[start:start + 1000]["text"]).input_ids:
            documents.append(torch.tensor(ids + [tokenizer.eos_token_id], dtype=torch.int32))
            count += len(ids) + 1
        if count >= need:
            break
    blocks = torch.cat(documents)[:need].reshape(args.blocks, args.length)
    args.train_data.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blocks, args.train_data)
    print(tuple(blocks.shape), "from", len(documents), "documents")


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


def train(args):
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

    weights, masks = [], []
    for layer in physical:
        for module in linears(layer).values():
            module.weight.data = module.weight.data.float()
            module.weight.requires_grad_(True)
            weights.append(module.weight)
            masks.append(module.weight.data != 0)
    kept = sum(mask.sum().item() for mask in masks) / sum(mask.numel() for mask in masks)

    plan = [tuple(item) for item in json.loads(args.plan.read_text())["plan"]] if args.plan \
        else layer_plan(depth, {})
    looped = {layer for layer, _ in plan if sum(index == layer for index, _ in plan) > 1}
    adapted = {int(n) for n in args.adapt_layers.split(",")} if args.adapt_layers \
        else (looped if args.pass_rank else set())
    if adapted and args.save_weights:
        raise SystemExit("saving is not supported with --pass-rank")
    count = {layer: sum(index == layer for index, _ in plan) for layer in adapted}
    for layer in adapted:
        add_pass_linears(physical[layer], count[layer], args.pass_rank)
    passes, seen = [], {}
    for position, (layer, gate) in enumerate(plan):
        if layer in looped or layer in adapted:
            passes.append(GatedPass(physical[layer], gate if layer in looped else None, position,
                                    seen.get(layer, 0), layer in adapted))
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

    def save():
        result["seconds"] = time.time() - started
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1) + "\n")

    started = time.time()
    result["curve"].append({"step": 0, "val": evaluate(val)})
    print(f"[{args.tag}] kept {kept:.4f} passes {len(plan)} gates {len(gates)} "
          f"adapter parameters {result['adapter_parameters']} "
          f"val PPL {result['curve'][0]['val']:.4f}", flush=True)
    order = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(args.seed))
    running, window = 0.0, time.time()
    for step in range(steps):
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
        student.model.layers = physical
        student.config.num_hidden_layers = depth
        for weight in weights:
            weight.requires_grad_(False)
            weight.data = weight.data.to(torch.bfloat16)
        student.save_pretrained(args.save_weights)
        torch.save(trained, args.save_weights / "schedule.pt")
        print("saved", args.save_weights, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "train"])
    parser.add_argument("--model", required=True, help="dense teacher (and tokenizer)")
    parser.add_argument("--data", type=Path, required=True, help="blocks.pt with val and test")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=24000, help="prepare: training blocks")
    parser.add_argument("--length", type=int, default=512, help="prepare: tokens per block")
    parser.add_argument("--weights", type=Path, help="pruned student")
    parser.add_argument("--plan", type=Path, help="extra-*.json whose looped schedule to train")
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
