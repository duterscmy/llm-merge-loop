#!/usr/bin/env python
"""Training-free WikiText-2 PPL of looped execution under fixed gates and SVD-LoRA."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.eval_come_loop_ppl import load_model, perplexity, wiki2_blocks
from loop import (LoopAdapters, adapter_layers, build_merge_aware_plan, final_merge_mapping,
                  temporary_execution_plan)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--merged-model", required=True)
    parser.add_argument("--merge-info", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--split", choices=["test", "validation"], default="test",
                        help="Use validation when the numbers will pick a configuration")
    parser.add_argument("--gates", nargs="+", default=["1,0", "1,0.25", "1,0.5", "1,0.75", "1,1",
                                                       "0.5,0.5", "0.75,0.75"])
    parser.add_argument("--lora-ranks", type=int, nargs="*", default=[16, 64, 256, 1024, 4096])
    parser.add_argument("--lora-gates", nargs="+", default=["1,1", "1,0.5"])
    args = parser.parse_args()

    with open(args.merge_info, encoding="utf-8") as handle:
        mapping = final_merge_mapping(json.load(handle))
    plan = build_merge_aware_plan(mapping)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if args.split == "test":
        blocks = wiki2_blocks(tokenizer, args.sequence_length, args.max_samples)
    else:
        text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"])
        ids = tokenizer(text, return_tensors="pt").input_ids
        count = ids.numel() // args.sequence_length
        blocks = ids[:, :count * args.sequence_length].reshape(count, args.sequence_length)
    model = load_model(args.merged_model)
    physical = sum(p.numel() for p in model.parameters())

    def run(name, gate, rank, factors=None):
        adapters = LoopAdapters(model, mapping, gate, False, rank).to(model.device)
        if rank:
            adapters.load_svd(factors)
        print(f"=== {name} ===", flush=True)
        with temporary_execution_plan(model, plan, adapter_layers(model, mapping, adapters)):
            ppl = perplexity(model, blocks)
        for hook in adapters._hooks:
            hook.remove()
        return {"gate": gate, "lora_rank": rank, "wiki2_ppl": ppl,
                "lora_parameters": sum(p.numel() for p in adapters.parameter_groups()["lora"]),
                "physical_parameters": physical}

    results = {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "samples": len(blocks), "split": args.split,
               "merge_mapping": mapping, "variants": {}}
    for spec in args.gates:
        gate = [float(value) for value in spec.split(",")]
        results["variants"][f"gate={spec}"] = run(f"gate={spec}", gate, 0)

    if args.lora_ranks:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype="auto",
                                                    device_map="auto", low_cpu_mem_usage=True).eval()
        factors = LoopAdapters(model, mapping).svd_residuals(model, base)
        del base
        torch.cuda.empty_cache()
        for rank in args.lora_ranks:
            for spec in args.lora_gates:
                gate = [float(value) for value in spec.split(",")]
                name = f"lora={rank} gate={spec}"
                results["variants"][name] = run(name, gate, rank, factors)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["wiki2_ppl"] for k, v in results["variants"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
