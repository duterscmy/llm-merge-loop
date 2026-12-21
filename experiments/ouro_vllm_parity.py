#!/usr/bin/env python
"""Does vLLM 0.26.0 compute the same next-token distributions as our Ouro forward pass?

Both engines read the same 32 sequences (prompt + a reasoning trace of the original at 2 loops) and write, for every
reasoning position, the top choice and the log-probability of the token that follows. Run once with --engine hf (the
environment of arrhenius_ouro.sbatch) and once with --engine vllm (arrhenius_vllm.sbatch), then --engine compare (CPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def sequences(args):
    from experiments.ouro_loop_distill import setup

    _, _, _, prompt = setup(args)
    questions = {q["id"]: q for q in json.loads(args.questions.read_text())}
    rows = [json.loads(line) for line in args.traces.open()][:args.count]
    return [(prompt(questions[r["key"].split("/")[0]]["question"]), r["tokens"]) for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run"])
    parser.add_argument("--engine", choices=["hf", "vllm", "compare"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.engine == "compare":
        a, b = (json.loads((args.out / f"{e}.json").read_text()) for e in ("hf", "vllm"))
        same = total = 0
        gap = []
        for x, y in zip(a, b):
            for (t1, l1), (t2, l2) in zip(x, y):
                same += t1 == t2
                total += 1
                gap.append(abs(l1 - l2))
        gap.sort()
        print(f"{total} positions: same top choice {same / total:.4f}; |difference in log p of the next token| "
              f"mean {sum(gap) / len(gap):.4f}, median {gap[len(gap) // 2]:.4f}, 99th percentile {gap[int(0.99 * len(gap))]:.4f}")
        return
    data = sequences(args)
    out = []
    if args.engine == "vllm":
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        llm = LLM(model=args.model, dtype="bfloat16", trust_remote_code=True, hf_overrides={"total_ut_steps": args.depth},
                  max_model_len=max(len(p) + len(t) for p, t in data) + 8, gpu_memory_utilization=0.85,
                  enable_prefix_caching=False)
        params = SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0)
        results = llm.generate([TokensPrompt(prompt_token_ids=p + t) for p, t in data], params, use_tqdm=False)
        for (p, t), result in zip(data, results):
            rows = []
            for i, following in enumerate(t):
                table = result.prompt_logprobs[len(p) + i]  # distribution over the token at this position
                top = min(table.items(), key=lambda kv: kv[1].rank)[0]
                rows.append((top, table[following].logprob))
            out.append(rows)
    else:
        import torch
        import torch.nn.functional as F

        from experiments.ouro_tta import load

        model = load(args, torch.bfloat16)
        with torch.no_grad():
            for p, t in data:
                ids = torch.tensor([p + t], device="cuda")
                place = torch.arange(ids.shape[1], device="cuda")[None]
                state = model.model.embed_tokens(ids)
                rotary = model.model.rotary_emb(state, place)
                for loop in range(args.depth):
                    for layer in model.model.layers:
                        state = layer(state, attention_mask=None, position_ids=place, past_key_value=None,
                                      use_cache=False, cache_position=None, position_embeddings=rotary, current_ut=loop)
                    state = model.model.norm(state)
                logits = model.lm_head(state[0, len(p) - 1:len(p) + len(t) - 1]).float()
                logp = F.log_softmax(logits, -1)
                following = torch.tensor(t, device="cuda")
                out.append(list(zip(logits.argmax(-1).tolist(), logp[torch.arange(len(t)), following].tolist())))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.engine}.json").write_text(json.dumps(out))
    print("written", len(out), flush=True)


if __name__ == "__main__":
    main()
