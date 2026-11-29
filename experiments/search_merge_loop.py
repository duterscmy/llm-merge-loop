#!/usr/bin/env python
"""Training-free search over merge candidates and per-pass loop gates.

Candidates are CoMe checkpoints (name=dir containing *_info.json and the merged model)
and merges built in memory from the dense model on the same layer pairs: the mean of
the two layers, or simply the first / second layer. For each candidate the script
measures, on WikiText-2 validation, the merged model, single-pass residual scaling
(the no-loop control for gating) and looped execution under a grid of gates with a
per-layer refinement. Test PPL is reported only for configurations picked on validation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.eval_come_loop_ppl import perplexity
from loop import (LoopAdapters, adapter_layers, build_merge_aware_plan, final_merge_mapping,
                  temporary_execution_plan)

LOOP_GRID = [(1, 1), (0.5, 0.5), (0.45, 0.45), (0.4, 0.4), (0.35, 0.35), (0.3, 0.3),
             (0.6, 0.4), (0.5, 0.4), (0.5, 0.3), (0.4, 0.5), (0.4, 0.6), (0.3, 0.5),
             (0.7, 0.3), (0.3, 0.7), (0.6, 0.6), (0.6, 0.3)]
CONTROL_GRID = [(0.9, 0), (0.8, 0), (0.7, 0), (0.6, 0)]


def blocks_for(tokenizer, split, length, limit):
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids
    count = ids.numel() // length
    if limit:
        count = min(count, limit)
    return ids[:, :count * length].reshape(count, length)


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto",
                                                low_cpu_mem_usage=True).eval()


def construct(base, pairs, mode):
    """Swap the dense model's layers for a merged stack; returns (mapping, original layers)."""
    original = list(base.model.layers)
    starts = {a: b for a, b in pairs}
    layers, mapping, index = [], [], 0
    while index < len(original):
        if index in starts:
            first, second = original[index], original[starts[index]]
            merged = copy.deepcopy(first)
            if mode == "second":
                merged.load_state_dict(second.state_dict())
            elif mode == "mean":
                other = second.state_dict()
                merged.load_state_dict({k: ((v.float() + other[k].float()) / 2).to(v.dtype)
                                        for k, v in first.state_dict().items()})
            layers.append(merged)
            mapping.append([index, starts[index]])
            index = starts[index] + 1
        else:
            layers.append(original[index])
            mapping.append(index)
            index += 1
    base.model.layers = nn.ModuleList(layers)
    base.config.num_hidden_layers = len(layers)
    return mapping, original


class Evaluator:
    def __init__(self, model, mapping):
        self.model, self.mapping = model, mapping
        self.plan = build_merge_aware_plan(mapping)
        self.adapters = LoopAdapters(model, mapping, [1, 1]).to(model.device)
        self.keys = list(self.adapters.gate.keys())
        self.cache = {}

    def merged(self, blocks):
        return perplexity(self.model, blocks)

    def loop(self, gates, blocks, cache=True):
        """gates: one (g1, g2) per merged layer."""
        key = tuple(tuple(g) for g in gates)
        if cache and key in self.cache:
            return self.cache[key]
        with torch.no_grad():
            for name, (g1, g2) in zip(self.keys, gates):
                self.adapters.gate[name][0].fill_(g1)
                self.adapters.gate[name][1].fill_(g2)
        print(f"=== gates={key} ===", flush=True)
        with temporary_execution_plan(self.model, self.plan,
                                      adapter_layers(self.model, self.mapping, self.adapters)):
            ppl = perplexity(self.model, blocks)
        if cache:
            self.cache[key] = ppl
        return ppl


def search(model, mapping, val, test, refine_top):
    if any(isinstance(item, list) and len(item) != 2 for item in mapping):
        raise ValueError("Gate grid assumes every merged layer stands for exactly two layers")
    ev = Evaluator(model, mapping)
    groups = len(ev.keys)
    out = {"mapping": mapping, "val": {"merged": ev.merged(val)}}
    out["val"]["control"] = {f"{g[0]},{g[1]}": ev.loop([g] * groups, val) for g in CONTROL_GRID}
    uniform = {g: ev.loop([g] * groups, val) for g in LOOP_GRID}
    out["val"]["loop_uniform"] = {f"{g[0]},{g[1]}": ppl for g, ppl in uniform.items()}
    ranked = sorted(uniform, key=uniform.get)
    best = [ranked[0]] * groups
    best_ppl = uniform[ranked[0]]
    for group in range(groups):  # one coordinate pass over the best uniform choices
        for option in ranked[:refine_top]:
            trial = list(best)
            trial[group] = option
            ppl = ev.loop(trial, val)
            if ppl < best_ppl:
                best, best_ppl = trial, ppl
    control = min(CONTROL_GRID, key=lambda g: out["val"]["control"][f"{g[0]},{g[1]}"])
    out["val"]["best_loop"] = {"gates": best, "ppl": best_ppl}
    out["val"]["best_control"] = {"gates": control, "ppl": out["val"]["control"][f"{control[0]},{control[1]}"]}
    out["test"] = {"merged": ev.merged(test),
                   "loop_1_1": ev.loop([(1, 1)] * groups, test, cache=False),
                   "best_control": ev.loop([control] * groups, test, cache=False),
                   "best_loop": ev.loop(best, test, cache=False)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--candidates", nargs="*", default=[], help="name=directory of a CoMe run")
    parser.add_argument("--construct", nargs="*", default=["mean", "first", "second"])
    parser.add_argument("--pair-sets-file", help="JSON from select_pairs.py with extra layer-pair sets")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--save-dir", required=True, help="Where to save the best constructed merge")
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--refine-top", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "search.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    val = blocks_for(tokenizer, "validation", args.sequence_length, args.max_samples)
    test = blocks_for(tokenizer, "test", args.sequence_length, args.max_samples)

    def record(name, value):
        results[name] = value
        results_path.write_text(json.dumps(results, indent=2) + "\n")

    pair_sets = {}
    for spec in args.candidates:
        name, directory = spec.split("=", 1)
        infos = glob.glob(os.path.join(directory, "*_info.json"))
        models = [p for p in glob.glob(os.path.join(directory, "*")) if os.path.isdir(p)]
        if len(infos) != 1 or len(models) != 1:
            print(f"SKIP {name}: expected one info file and one model in {directory}", flush=True)
            continue
        mapping = final_merge_mapping(json.loads(Path(infos[0]).read_text()))
        pairs = tuple(tuple(item) for item in mapping if isinstance(item, list))
        pair_sets.setdefault(pairs, name)
        if name in results and "error" not in results[name]:
            continue
        try:
            model = load(models[0])
            value = search(model, mapping, val, test, args.refine_top)
            value.update(kind="come", model=models[0], info=infos[0])
            record(name, value)
        except Exception as error:  # keep the unattended sweep going
            record(name, {"error": repr(error)})
        model = None
        gc.collect()
        torch.cuda.empty_cache()

    if args.pair_sets_file:
        for name, pairs in json.loads(Path(args.pair_sets_file).read_text())["sets"].items():
            pair_sets.setdefault(tuple(tuple(pair) for pair in pairs), name)
    base = load(args.base_model)
    if "dense" not in results:
        record("dense", {"val": {"merged": perplexity(base, val)}, "test": {"merged": perplexity(base, test)}})
    for pairs, source in pair_sets.items():
        for mode in args.construct:
            name = f"{mode}@{source}"
            if name in results and "error" not in results[name]:
                continue
            mapping, original = construct(base, pairs, mode)
            try:
                value = search(base, mapping, val, test, args.refine_top)
                value.update(kind="constructed", mode=mode, pairs=pairs)
                record(name, value)
            except Exception as error:
                record(name, {"error": repr(error)})
            base.model.layers = nn.ModuleList(original)
            base.config.num_hidden_layers = len(original)

    ranked = sorted((n for n, v in results.items() if "val" in v and "best_loop" in v["val"]),
                    key=lambda n: results[n]["val"]["best_loop"]["ppl"])
    if not ranked:
        raise RuntimeError("No candidate finished")
    name = ranked[0]
    winner = results[name]
    if winner["kind"] == "constructed":
        save = Path(args.save_dir) / "best-constructed"
        mapping, original = construct(base, [tuple(p) for p in winner["pairs"]], winner["mode"])
        base.save_pretrained(save / "model", safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(save / "model")
        (save / "merge_info.json").write_text(json.dumps({"merge_info": [mapping]}) + "\n")
        model_path, info_path = str(save / "model"), str(save / "merge_info.json")
    else:
        model_path, info_path = winner["model"], winner["info"]
    best = {"name": name, "model": model_path, "info": info_path, "ranking": ranked,
            "gates": [g for pair in winner["val"]["best_loop"]["gates"] for g in pair]}
    (out_dir / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    print("BEST=" + json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
