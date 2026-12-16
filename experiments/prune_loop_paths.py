#!/usr/bin/env python
"""Training-free: PPL against the number of passes, and passes that use different weights.

  curve  run chosen layers T times, every gate 1 or every gate 1/T, on one saved model.
  paths  prune every layer with Wanda to half its weights, then run chosen layers twice with
         each pass using its own part of the weights. "stored" counts the union of the
         parts and "compute" their sum, both as fractions of the dense layer.

Gates of ``paths`` are selected on WikiText-2 validation; everything is reported on test.
Both modes save after every point and continue a partly finished result file.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from experiments.prune_loop import input_norms, keep_mask, layer_plan, linears, load, perplexity, schedule

GATES = [(1.0, 1.0), (0.75, 0.75), (0.5, 0.5), (1.0, 0.5), (1.0, 0.25)]
HEADS, NEURONS = "self_attn.o_proj", "mlp.down_proj"  # their inputs are the heads and the MLP neurons


def numbers(text):
    return [int(n) for n in text.split(",")]


def halves(score, pattern, core=0.0):
    """Two masks over the entries with score >= 0, the higher-scored half first.

    With ``core`` that top fraction goes to both and the rest alternates between them.
    """
    width = 4 if pattern == "2:4" else score.shape[1]
    groups = score.reshape(score.shape[0], -1, width)
    count = int((groups[0, 0] >= 0).sum())  # the same in every group
    order = groups.argsort(dim=2, descending=True)[..., :count]
    top = round(core * count)
    if core:
        picks = [torch.cat([order[..., :top], order[..., top + k::2]], dim=2) for k in (0, 1)]
    else:
        picks = [order[..., :count // 2], order[..., count // 2:]]
    return [torch.zeros_like(groups, dtype=torch.bool).scatter_(2, pick, True).reshape(score.shape)
            for pick in picks]


def run_curve(args):
    out, result = start(args)
    model = load(args.weights or args.model)
    depth = len(model.model.layers)
    test = blocks(args, "test")

    def point(key, plan):
        if key not in result["points"]:
            with schedule(model, plan):
                result["points"][key] = perplexity(model, test)
            print(key, f"{result['points'][key]:.4f}", flush=True)
            save(out, result)
        return result["points"][key]

    result.setdefault("points", {})
    base = point("base", layer_plan(depth, {}))
    for layers in args.layers:
        for name in ("split", "full"):
            for passes in args.passes:
                gates = (1.0 if name == "full" else 1 / passes,) * passes
                ppl = point(f"{layers}|{name}|{passes}", layer_plan(depth, {n: gates for n in numbers(layers)}))
                if ppl > 100 * base:
                    break
    result["done"] = True
    save(out, result)


@torch.no_grad()
def run_paths(args):
    out, result = start(args)
    model = load(args.model)
    data = torch.load(args.data)
    calib, depth = data["calib"][:args.calib_samples], len(model.model.layers)
    val, test = blocks(args, "val"), blocks(args, "test")
    pattern = "2:4" if args.setting == "nm24" else "unstructured"
    looped = numbers(args.layers[0])
    dense, stored, norms = {}, {}, {}
    for index, layer in enumerate(model.model.layers):  # sequential Wanda, as in prune_loop.wanda
        stats = input_norms(model, calib, [index], stop_after=index)
        for name, module in linears(layer).items():
            norm = stats[(index, name)]
            mask = keep_mask(module.weight.abs().float() * norm, 0.5, pattern)
            if index in looped:
                dense[index, name], stored[index, name] = module.weight.clone(), mask
                norms[index, name] = norm
            module.weight.mul_(mask)
    print("pruned", flush=True)

    # Every looped layer gets a twin that runs right after it, so each pass has its own weights.
    twin = {layer: depth + k for k, layer in enumerate(looped)}
    model.model.layers = nn.ModuleList([*model.model.layers, *(copy.deepcopy(model.model.layers[n]) for n in looped)])

    def plan(gates):
        return [(n, g) for layer in range(depth)
                for n, g in (((layer, gates[0]), (twin[layer], gates[1])) if layer in twin and gates[1]
                             else ((layer, 1.0),))]

    def assign(masks):
        """masks(key) -> the two weight masks of one linear; returns stored and compute fractions."""
        union = used = total = 0
        for (layer, name), weight in dense.items():
            first, second = masks((layer, name))
            for index, mask in ((layer, first), (twin[layer], second)):
                linears(model.model.layers[index])[name].weight.copy_(weight * mask)
            union, used = union + (first | second).sum().item(), used + (first.sum() + second.sum()).item()
            total += weight.numel()
        return union / total, used / total

    def score(key, norm):
        return dense[key].abs().float() * norm[key]

    def within(key, value):
        return value.masked_fill(~stored[key], -1)

    # Second-pass activations, measured with both passes using the stored weights at half steps.
    assign(lambda key: (stored[key], stored[key]))
    half = plan((0.5, 0.5))
    place = {position: index for position, (index, _) in enumerate(half)}
    with schedule(model, half):
        wanted = [position for position, index in place.items() if index >= depth]
        stats = input_norms(model, calib, wanted)
    second = {(looped[place[position] - depth], name.removeprefix("layer.")): value
              for (position, name), value in stats.items()}
    own = {key: keep_mask(score(key, second), 0.5, pattern) for key in dense}
    result["natural_overlap"] = (sum((own[k] & stored[k]).sum().item() for k in dense)
                                 / sum(stored[k].sum().item() for k in dense))
    print("share of the first mask that pass 2 would pick again", result["natural_overlap"], flush=True)

    heads = model.config.num_key_value_heads
    generator = torch.Generator(device=model.device).manual_seed(0)

    def units(layer, name, random, core):
        """Two column masks over whole MLP neurons, or over key-value groups of heads."""
        key = (layer, name)
        value = ((dense[key] * stored[key]).float().norm(dim=0) * norms[key]).square()
        if name == HEADS:
            value = value.reshape(heads, -1).sum(1)
        if random:
            value = torch.rand(value.shape, device=value.device, generator=generator)
        parts = [part[0] for part in halves(value[None], "unstructured", core)]
        return [part.repeat_interleave(dense[key].shape[1] // len(part)) for part in parts]

    def by_unit(random=False, core=0.0):
        def masks(key):
            if key[1] not in (HEADS, NEURONS):  # the rest only feeds units that are off in this pass
                return stored[key], stored[key]
            return [stored[key] & part for part in units(*key, random, core)]
        return masks

    def by_weight(random=False, core=0.0):
        def masks(key):
            value = torch.rand(dense[key].shape, device=model.device, generator=generator) if random \
                else score(key, norms)
            return halves(within(key, value), pattern, core)
        return masks

    everything = lambda key: torch.ones_like(stored[key])
    nothing = lambda key: torch.zeros_like(stored[key])
    arms = {
        "single": lambda key: (stored[key], nothing(key)),
        "single_dense": lambda key: (everything(key), nothing(key)),
        "same_twice": lambda key: (stored[key], stored[key]),
        "weights_split": by_weight(),
        "weights_split_random": by_weight(random=True),
        "units_split": by_unit(),
        "units_split_random": by_unit(random=True),
        "units_core": by_unit(core=0.4),
        "own_wanda": lambda key: (stored[key], own[key]),
        "complement": lambda key: (stored[key], ~stored[key]),
    }
    if pattern == "unstructured":
        arms["weights_core"] = by_weight(core=0.4)
    result.setdefault("arms", {})
    for name, masks in arms.items():
        if name in result["arms"]:
            continue
        stored_fraction, compute = assign(masks)
        if name.startswith("units"):  # q, k, v, up and gate rows of inactive units are skipped too
            compute = 0.5 * (1.4 if "core" in name else 1.0)
        grid = [(1.0, 0.0)] if name.startswith("single") else GATES
        trials = {}
        for gates in grid:
            with schedule(model, plan(gates)):
                trials[gates] = perplexity(model, val)
        gates = min(trials, key=trials.get)
        with schedule(model, plan(gates)):
            ppl = perplexity(model, test)
        result["arms"][name] = {"stored": stored_fraction, "compute": compute, "gates": gates,
                                "val": {str(g): v for g, v in trials.items()}, "test": ppl}
        print(name, json.dumps(result["arms"][name]), flush=True)
        save(out, result)
    result["done"] = True
    save(out, result)


def blocks(args, split):
    data = torch.load(args.data)[split]
    count = args.val_blocks if split == "val" else args.test_blocks
    return data[::max(1, len(data) // count)][:count] if count else data


def start(args):
    out = args.output / f"{args.mode}-{args.tag}.json"
    result = json.loads(out.read_text()) if out.exists() else {
        "weights": str(args.weights or args.model), "setting": args.setting, "layers": args.layers}
    if result.get("done"):
        raise SystemExit("already finished")
    return out, result


def save(out, result):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["curve", "paths"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/prune-loop"))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--weights", type=Path, help="curve: saved model (default: --model)")
    parser.add_argument("--setting", choices=["u50", "nm24"], default="nm24", help="paths: Wanda pattern")
    parser.add_argument("--layers", nargs="+", default=["1,8,9,11,13", "7,8,9,10,11,12,13,14,15"],
                        help="layer sets to loop; paths uses the first")
    parser.add_argument("--passes", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--val-blocks", type=int, default=16)
    parser.add_argument("--test-blocks", type=int, default=0, help="0 = all")
    args = parser.parse_args()
    started = time.time()
    {"curve": run_curve, "paths": run_paths}[args.mode](args)
    print(f"finished in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
