#!/usr/bin/env python
"""How many loops does each token need? Ouro-1.4B run for 1 to 8 loops on four kinds of text.

Every loop of Ouro ends in a state that can be read out, so the number of loops, and how the
readouts are combined, can adapt to the input without touching the weights or the KV cache.

  prepare  (CPU, internet) 64 fit and 128 test texts of 1024 tokens from each domain.
  collect  (GPU) per token and loop: loss, whether the top token is right, and the signals a
           controller may use (entropy, top probability, change from the previous loop, exit gate).
           Also the loss of logits extrapolated along the loops, and of rescaled logits.

Policies are compared offline in ouro_depth_report.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

LOOPS, LENGTH = 8, 1024
FIT, TEST = 64, 128
DOMAINS = ("wiki", "code", "math-web", "papers")
EXTRAPOLATE = (-0.5, -0.25, 0.25, 0.5, 1.0)  # logits4 + a (logits4 - logits3)
TEMPERATURE = (0.8, 0.9, 1.1, 1.25)  # logits4 / T


def prepare(args):
    from datasets import load_dataset
    from tokenizers import Tokenizer

    from experiments.prune_loop_distill import SOURCES

    tokenizer = Tokenizer.from_file(f"{args.model}/tokenizer.json")
    wiki = torch.load(args.work / "data.pt")
    blocks = {"wiki": torch.cat([wiki["dev"][:FIT], wiki["test"][:TEST]])}
    for domain in DOMAINS[1:]:
        dataset, file, text_of = SOURCES[domain]
        rows = []
        for row in load_dataset(dataset, data_files={"train": file}, split="train", streaming=True):
            ids = tokenizer.encode(text_of(row) or "", add_special_tokens=False).ids
            if len(ids) >= LENGTH:
                rows.append(ids[:LENGTH])
            if len(rows) == FIT + TEST:
                break
        blocks[domain] = torch.tensor(rows)
        print(domain, blocks[domain].shape, flush=True)
    torch.save(blocks, args.work / "depth-data.pt")


@torch.no_grad()
def collect(args):
    from experiments.ouro_tta import load

    blocks = torch.load(args.work / "depth-data.pt")
    model = load(args)
    torch.set_float32_matmul_precision("high")
    body = model.model
    for domain, ids in blocks.items():
        out = args.work / f"depth-{domain}.pt"
        if out.exists():
            continue
        started, parts = time.time(), []
        for i in range(0, len(ids), 2):
            x = ids[i:i + 2].cuda()
            target = x[:, 1:, None]
            state = body.embed_tokens(x)
            position = torch.arange(LENGTH, device=x.device)
            rotary = body.rotary_emb(state, position[None])
            record = {key: [] for key in ("loss", "right", "entropy", "top", "kl", "gate", "change")}
            logits, before = {}, None
            for loop in range(LOOPS):
                previous = state
                for layer in body.layers:
                    state = layer(state, attention_mask=None, position_ids=position[None], past_key_value=None,
                                  use_cache=False, cache_position=position, position_embeddings=rotary,
                                  current_ut=loop)
                state = body.norm(state)
                raw = model.lm_head(state[:, :-1]).float()
                logp = raw.log_softmax(-1)
                p = logp.exp()
                top, guess = p.max(-1)
                record["loss"].append(-logp.gather(-1, target)[..., 0])
                record["right"].append((guess == target[..., 0]).float())
                record["entropy"].append(-(p * logp).sum(-1))
                record["top"].append(top)
                record["kl"].append(torch.zeros_like(top) if before is None else (p * (logp - before)).sum(-1))
                record["gate"].append(body.early_exit_gate(state[:, :-1]).float().sigmoid()[..., 0])
                record["change"].append(((state - previous).norm(dim=-1) / previous.norm(dim=-1))[:, :-1])
                before = logp
                if loop in (2, 3):
                    logits[loop] = raw
            variants = [logits[3] + a * (logits[3] - logits[2]) for a in EXTRAPOLATE]
            variants += [logits[3] / t for t in TEMPERATURE]
            flat = target[..., 0].flatten()
            record["variant"] = [F.cross_entropy(v.flatten(0, 1), flat, reduction="none").view(len(x), -1)
                                 for v in variants]
            parts.append({key: torch.stack(value, -1).cpu() for key, value in record.items()})
        torch.save({key: torch.cat([part[key] for part in parts]) for key in parts[0]}, out)
        print(f"{domain} done in {time.time() - started:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "collect"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "collect": collect}[args.stage](args)


if __name__ == "__main__":
    main()
