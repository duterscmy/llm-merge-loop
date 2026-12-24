#!/usr/bin/env python
"""Ouro-1.4B-Thinking on vLLM 0.26.0 (the last release with native Ouro), same protocol as ouro_loop_distill.py sample.

Every token runs --depth loops (vLLM reads total_ut_steps from the config; each loop keeps its own keys and values,
as in ouro_depth_length.py). One reasoning trace per sample up to --longest tokens, then after every cut in --cuts
the model is asked for the boxed answer (greedy, at most 64 tokens). Files: think.jsonl and answer.jsonl in --out,
in the format ouro_loop_distill.py report reads.

Also runs ordinary models (e.g. Qwen3-1.7B in thinking mode) with --depth 0.

  sample  --questions FILE --depth 2 --longest 1024 --cuts 512 1024 --samples 2 --out DIR [--say-budget]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sample"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, help="unused, for the shared sbatch script")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 0))
    parser.add_argument("--depth", type=int, default=2, help="loops per token (Ouro); 0 for a model without loops")
    parser.add_argument("--longest", type=int, default=1024)
    parser.add_argument("--cuts", type=int, nargs="+", default=[1024])
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--say-budget", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from experiments.ouro_depth_length import ANSWER, closed
    from experiments.ouro_loop_distill import setup

    _, tokenizer, ends, prompt = setup(args)
    first, last = args.part
    questions = json.loads(args.questions.read_text())[first:last or None]
    prompts = {q["id"]: prompt(q["question"], args.longest if args.say_budget else None) for q in questions}
    longest_prompt = max(map(len, prompts.values()))
    llm = LLM(model=args.model, dtype="bfloat16", trust_remote_code=True, seed=args.seed, hf_overrides={"total_ut_steps": args.depth} if args.depth else None,
              max_model_len=longest_prompt + args.longest + 64 + 8, gpu_memory_utilization=0.88,
              enable_prefix_caching=True)
    args.out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    keys, inputs = [], []
    for number in range(args.samples):
        for name, ids in prompts.items():
            keys.append(f"{name}/{number}")
            inputs.append(TokensPrompt(prompt_token_ids=ids))
    think = SamplingParams(temperature=args.temperature, max_tokens=args.longest, stop_token_ids=sorted(ends),
                           seed=None, skip_special_tokens=False)
    traces = {}
    with (args.out / "think.jsonl").open("w") as file:
        for key, result in zip(keys, llm.generate(inputs, think, use_tqdm=False)):
            tokens = list(result.outputs[0].token_ids)
            traces[key] = tokens
            print(json.dumps({"key": key, "tokens": tokens}), file=file)
    thought = time.time() - began
    suffix = tokenizer(ANSWER, add_special_tokens=False).input_ids
    asks, names = [], []
    for key, tokens in traces.items():
        body = tokens[:-1] if tokens and tokens[-1] in ends else tokens
        for cut in sorted({min(c, len(body)) for c in args.cuts}):
            names.append(f"{key}/{cut}")
            asks.append(TokensPrompt(prompt_token_ids=prompts[key.split("/")[0]] + body[:cut] + suffix))
    answer = SamplingParams(temperature=0.0, max_tokens=64, stop_token_ids=sorted(ends), skip_special_tokens=False)
    with (args.out / "answer.jsonl").open("w") as file:
        for key, result in zip(names, llm.generate(asks, answer, use_tqdm=False)):
            tokens = list(result.outputs[0].token_ids)
            print(json.dumps({"key": key, "answer": closed(tokenizer.decode(tokens)), "tokens": tokens}), file=file)
    count = sum(map(len, traces.values()))
    print(f"{len(traces)} traces, {count} reasoning tokens in {thought:.0f} s ({count / thought:.0f} tokens/s); "
          f"answers {time.time() - began - thought:.0f} s", flush=True)


if __name__ == "__main__":
    main()
