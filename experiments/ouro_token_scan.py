#!/usr/bin/env python
"""Where would one more loop change the next token? One pass over finished 2-loop reasoning traces.

When every later token runs 2 loops, a deeper loop at one position can only matter through the token
it picks: keys and values of loops 1 and 2 stay the same. The distance between the sampling
distributions after 2 and after more loops is therefore the chance that looping on changes anything.
Deeper loops see exact keys and values of all earlier tokens, which favours looping.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def kind(text):
    text = text.strip()
    if any(c.isdigit() for c in text):
        return "number"
    if not text:
        return "space"
    return "word" if any(c.isalpha() for c in text) else "symbol"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--name", default="b2048")
    parser.add_argument("--samples", type=int, default=2, help="traces per question")
    parser.add_argument("--cap", type=int, default=1024, help="length at which a trace was cut")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from experiments.ouro_depth_length import ASK, read
    from experiments.ouro_tta import load

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = load(args, torch.bfloat16)
    body, rows, texts = model.model, [], []
    questions = {q["id"]: q for q in json.loads((args.work / "questions.json").read_text())}
    used = 0
    for key, trace in read(args.work / f"{args.name}-think-2.jsonl").items():
        name, sample = key.split("/")
        tokens = trace["tokens"]
        if int(sample) >= args.samples or not (trace["finished"] or len(tokens) >= args.cap):
            continue
        prompt = tokenizer(tokenizer.apply_chat_template(
            [{"role": "user", "content": questions[name]["question"] + ASK}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)).input_ids
        ids = torch.tensor([prompt + tokens], device="cuda")
        place = torch.arange(ids.shape[1], device="cuda")[None]
        with torch.no_grad():
            state = body.embed_tokens(ids)
            rotary, p = body.rotary_emb(state, place), []
            for loop in range(4):
                for layer in body.layers:
                    state = layer(state, attention_mask=None, position_ids=place, past_key_value=None, use_cache=False,
                                  cache_position=None, position_embeddings=rotary, current_ut=loop)
                state = body.norm(state)
                logits = model.lm_head(state[0, len(prompt) - 1:-1]).float()
                p.append((logits / args.temperature).softmax(-1))
            far = lambda a, b: (p[a - 1] - p[b - 1]).abs().sum(-1) / 2
            top = [q.argmax(-1) for q in p]
            new = torch.tensor(tokens, device="cuda")
            rows.append(torch.stack([
                far(2, 3), far(2, 4), far(3, 4), far(1, 2), torch.special.entr(p[1]).sum(-1), 1 - p[1].amax(-1),
                (top[1] != top[2]).float(), (top[1] != top[3]).float(), (top[1] == new).float(),
                torch.full_like(far(1, 2), float(name.startswith("math"))),
                torch.arange(len(tokens), device="cuda") / len(tokens)], 1).cpu().numpy())
        texts += [tokenizer.decode([t]) for t in tokens]
        used += 1
    x = np.concatenate(rows)
    np.savez_compressed(args.work / f"{args.name}-token-scan.npz", x=x, lengths=[len(r) for r in rows])
    t23, t24, t34, t12, entropy, unsure, flip3, flip4, _, is_math, where = x.T
    out = {"traces": used, "questions": len({k for k in questions}), "tokens": len(x)}

    def share(order, target, part):
        """Part of the summed target that lies in the positions ranked highest by order."""
        pick = np.argsort(-order, kind="stable")[:int(part * len(x))]
        return float(target[pick].sum() / target.sum())

    for label, t in (("2 to 3", t23), ("2 to 4", t24), ("3 to 4", t34)):
        out[label] = {"mean distance": float(t.mean()), "changed tokens per trace": float(t.sum() / used),
                      "above": {str(c): float((t > c).mean()) for c in (0.05, 0.1, 0.3, 0.5)},
                      "gsm8k": float(t[is_math == 0].mean()), "math": float(t[is_math == 1].mean()),
                      "by third of the trace": [float(t[(where >= i / 3) & (where < (i + 1) / 3)].mean()) for i in range(3)]}
    out["top choice differs"] = {"2 to 3": float(flip3.mean()), "2 to 4": float(flip4.mean())}
    out["share of the 2-to-4 distance"] = {
        str(part): {"best possible": share(t24, t24, part), "entropy after 2": share(entropy, t24, part),
                    "1 - top probability after 2": share(unsure, t24, part), "distance 1 to 2": share(t12, t24, part)}
        for part in (0.05, 0.1, 0.2, 0.3)}
    kinds = np.array([kind(s) for s in texts])
    out["by kind of token written"] = {k: {"part of tokens": float((kinds == k).mean()), "mean distance": float(t24[kinds == k].mean())}
                                       for k in sorted(set(kinds))}
    hot = t24 > 0.3
    out["most common tokens above 0.3"] = Counter(s for s, h in zip(texts, hot) if h).most_common(25)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
