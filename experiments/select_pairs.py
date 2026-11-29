#!/usr/bin/env python
"""Pick layers to fold into a neighbour with selectors from the layer-pruning literature.

Selectors (all on WikiText-2 train, so validation/test stay untouched):
  bi      ShortGPT block influence, 1 - cos(h_l, h_{l+1})
  xmerge  XMerge cross-axis score, max(z(relative change), z(block influence))
  greedy  SLEB-style: repeatedly drop the layer whose removal hurts calibration loss least
Each selector yields the layers to drop; "<name>-prev" pairs each with the layer before
it and "<name>-next" with the layer after it, so the search can keep either neighbour.
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick(scores, count, eligible):
    chosen = []
    for layer in sorted(eligible, key=lambda l: scores[l]):
        # Keep two untouched layers between picks so prev/next pairs never overlap.
        if all(abs(layer - other) >= 3 for other in chosen):
            chosen.append(layer)
        if len(chosen) == count:
            return sorted(chosen)
    raise RuntimeError("Not enough non-adjacent layers")


@torch.no_grad()
def loss_of(model, blocks):
    total = 0.0
    for block in blocks:
        x = block.unsqueeze(0).to(model.device)
        total += model(input_ids=x, labels=x, use_cache=False).loss.float().item()
    return total / len(blocks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remove", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    count = ids.numel() // args.length
    order = torch.randperm(count, generator=torch.Generator().manual_seed(args.seed))[:args.samples]
    blocks = ids[:count * args.length].reshape(count, args.length)[order]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto",
                                                 low_cpu_mem_usage=True).eval()
    depth = len(model.model.layers)
    eligible = list(range(1, depth - 1))

    bi = torch.zeros(depth, dtype=torch.float64)
    rm = torch.zeros(depth, dtype=torch.float64)
    with torch.no_grad():
        for block in blocks:
            hidden = model(input_ids=block.unsqueeze(0).to(model.device), output_hidden_states=True,
                           use_cache=False).hidden_states
            for layer in range(depth):
                a, b = hidden[layer].float(), hidden[layer + 1].float()
                bi[layer] += (1 - torch.cosine_similarity(a, b, dim=-1)).mean().item()
                rm[layer] += ((b - a).norm(dim=-1) / (a.norm(dim=-1) + 1e-6)).mean().item()
    bi, rm = bi / len(blocks), rm / len(blocks)
    index = torch.tensor(eligible)
    z = lambda v: (v - v[index].mean()) / v[index].std()
    fused = torch.maximum(z(rm), z(bi))
    dropped = {"bi": pick(bi.tolist(), args.remove, eligible),
               "xmerge": pick(fused.tolist(), args.remove, eligible)}

    original = list(model.model.layers)
    greedy, trace = [], []
    for _ in range(args.remove):
        losses = {}
        for layer in eligible:
            if any(abs(layer - other) < 3 for other in greedy):
                continue
            keep = [m for i, m in enumerate(original) if i != layer and i not in greedy]
            model.model.layers = nn.ModuleList(keep)
            model.config.num_hidden_layers = len(keep)
            losses[layer] = loss_of(model, blocks[:16])
        best = min(losses, key=losses.get)
        greedy.append(best)
        trace.append({str(k): v for k, v in losses.items()})
    model.model.layers = nn.ModuleList(original)
    model.config.num_hidden_layers = depth
    dropped["greedy"] = sorted(greedy)

    sets = {}
    for name, layers in dropped.items():
        sets[f"{name}-prev"] = [[layer - 1, layer] for layer in layers]
        sets[f"{name}-next"] = [[layer, layer + 1] for layer in layers]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"dropped": dropped, "sets": sets, "block_influence": bi.tolist(),
                                       "relative_change": rm.tolist(), "xmerge_score": fused.tolist(),
                                       "greedy_losses": trace}, indent=2) + "\n")
    print(json.dumps({"dropped": dropped, "sets": sets}), flush=True)


if __name__ == "__main__":
    main()
