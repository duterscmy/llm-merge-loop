#!/usr/bin/env python
"""Greedy-decoding GSM8K (8-shot) and HumanEval (pass@1) for a dense or merged model.

Looped schedules keep the KV cache by giving every logical layer position its own cache
slot (see ``Positioned``); ``--check-cache`` compares cached and uncached decoding.
HumanEval runs model-written code: each program gets its own subprocess, temporary
working directory and timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from experiments.eval_come_loop_ppl import load_model
from torch import nn

from loop import (LoopAdapters, adapter_layers, build_merge_aware_plan, final_merge_mapping,
                  temporary_execution_plan)

USE_CACHE = True
GSM_STOP = ["\n\nQuestion:", "\nQuestion:"]
HE_STOP = ["\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint(", "\nassert "]
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


class Positioned(nn.Module):
    """Point the wrapped layer's attention at this logical depth's KV-cache slot."""

    def __init__(self, module: nn.Module, position: int):
        super().__init__()
        self.module, self.position = module, position

    def forward(self, *args, **kwargs):
        layer = getattr(self.module, "layer", self.module)  # LoopPass wraps the physical layer
        layer.self_attn.layer_idx = self.position
        return self.module(*args, **kwargs)


def clean_answer(text: str) -> str:
    """GSM8K reference solution without calculator annotations, ending in 'The answer is N.'"""
    body, final = text.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is {final.strip()}."


def to_number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm_prediction(completion: str) -> float | None:
    match = re.search(r"The answer is\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", completion)
    if match:
        return to_number(match.group(1))
    numbers = NUMBER.findall(completion)
    return to_number(numbers[-1]) if numbers else None


def truncate(text: str, stops: list[str]) -> str:
    cut = min((text.find(stop) for stop in stops if stop in text), default=len(text))
    return text[:cut]


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int, stops: list[str],
             batch_size: int) -> list[str]:
    outputs = [""] * len(prompts)
    # Longest prompts first so a batch that fits early keeps fitting.
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch = tokenizer([prompts[i] for i in indices], return_tensors="pt", padding=True).to(model.device)
        generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                   stop_strings=stops, tokenizer=tokenizer, use_cache=USE_CACHE,
                                   pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(generated[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        for index, text in zip(indices, texts):
            outputs[index] = truncate(text, stops)
        print(f"generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return outputs


def run_gsm8k(model, tokenizer, args) -> dict:
    data = load_dataset("openai/gsm8k", "main")
    shots = "".join(f"Question: {row['question']}\nAnswer: {clean_answer(row['answer'])}\n\n"
                    for row in data["train"].select(range(8)))
    test = data["test"].select(range(min(args.limit or len(data["test"]), len(data["test"]))))
    prompts = [f"{shots}Question: {row['question']}\nAnswer:" for row in test]
    completions = generate(model, tokenizer, prompts, 320, GSM_STOP, args.batch_size)
    records, correct = [], 0
    for row, completion in zip(test, completions):
        target = to_number(row["answer"].split("####")[1].strip())
        prediction = gsm_prediction(completion)
        ok = prediction is not None and target is not None and abs(prediction - target) < 1e-4
        correct += ok
        records.append({"completion": completion, "prediction": prediction, "target": target, "correct": ok})
    return {"accuracy": correct / len(records), "samples": len(records), "records": records}


def run_humaneval(model, tokenizer, args) -> dict:
    test = load_dataset("openai/openai_humaneval", split="test")
    test = test.select(range(min(args.limit or len(test), len(test))))
    completions = generate(model, tokenizer, [row["prompt"] for row in test], 512, HE_STOP, args.batch_size)
    records, passed = [], 0
    for row, completion in zip(test, completions):
        program = f"{row['prompt']}{completion}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.py"
            path.write_text(program, encoding="utf-8")
            try:
                result = subprocess.run([sys.executable, "-I", str(path)], cwd=directory, timeout=20,
                                        capture_output=True, env={"PATH": os.environ.get("PATH", "")})
                ok = result.returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        passed += ok
        records.append({"task_id": row["task_id"], "completion": completion, "passed": ok})
    return {"pass@1": passed / len(records), "samples": len(records), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--merged-model", help="Omit to evaluate the dense base model")
    parser.add_argument("--merge-info")
    parser.add_argument("--trainer-state")
    parser.add_argument("--variant", choices=["merged", "merge_aware"], default="merged")
    parser.add_argument("--loop-gates", type=float, nargs="+",
                        help="Fixed per-pass gates for an untrained gated loop")
    parser.add_argument("--check-cache", action="store_true",
                        help="Also decode a few prompts without the KV cache and compare")
    parser.add_argument("--tasks", nargs="+", default=["gsm8k", "humaneval"], choices=["gsm8k", "humaneval"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    mapping = None
    if args.merge_info:
        mapping = final_merge_mapping(json.loads(Path(args.merge_info).read_text()))
    model = load_model(args.merged_model or args.base_model, args.trainer_state, mapping)
    adapters = getattr(model, "loop_adapters", None)
    if args.loop_gates:
        adapters = LoopAdapters(model, mapping, args.loop_gates).to(model.device)
        adapters.single_pass = False
    physical = len(model.model.layers)
    plan = list(range(physical))
    logical = list(model.model.layers)
    if args.variant == "merge_aware":
        plan = build_merge_aware_plan(mapping)
        logical = [model.model.layers[index] for index in plan]
    if adapters is not None:
        if args.variant != ("merged" if adapters.single_pass else "merge_aware"):
            raise ValueError("Variant does not match the schedule the adapters were trained with")
        logical = adapter_layers(model, mapping, adapters)
    logical = [Positioned(module, position) for position, module in enumerate(logical)]

    runners = {"gsm8k": run_gsm8k, "humaneval": run_humaneval}
    payload = {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "model": args.merged_model or args.base_model,
               "trainer_state": args.trainer_state, "layers": physical, "variant": args.variant,
               "execution_plan": plan, "loop_gates": args.loop_gates, "limit": args.limit}
    global USE_CACHE
    with temporary_execution_plan(model, plan, logical):
        if args.check_cache:
            prompts = [row["prompt"] for row in load_dataset("openai/openai_humaneval", split="test").select(range(4))]
            cached = generate(model, tokenizer, prompts, 96, HE_STOP, 4)
            USE_CACHE = False
            uncached = generate(model, tokenizer, prompts, 96, HE_STOP, 4)
            USE_CACHE = True
            payload["cache_check"] = {"identical": sum(a == b for a, b in zip(cached, uncached)), "of": 4}
            print("CACHE_CHECK", payload["cache_check"], flush=True)
        for task in args.tasks:
            print(f"=== {task} ===", flush=True)
            payload[task] = runners[task](model, tokenizer, args)
            print(task, {k: v for k, v in payload[task].items() if k != "records"}, flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
