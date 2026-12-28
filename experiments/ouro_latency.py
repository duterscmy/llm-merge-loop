#!/usr/bin/env python
"""Batch-1 wall clock of Ouro decoding with per-token loop counts, KV completion included (no grading).

Replays saved traces (ouro_depth_controller.py eval --save-depths: prompt, tokens, depth per token): the same text is
decoded token by token with the depths forced, so methods differ only in loops and completion. Completion as in
ouro_exit.decode_deferred: a token that stops after loop d is written at once; its missing loops k > d run later, in
one batch with the next token that reaches loop k, so every key and value is exact (W = sum_t max_{s>=t} d_s).

Variants on the same window of each trace:
  gate         the trace's own depths, with the exit-gate readout computed after loops 1-3 as the rule does;
  gate-nohead  the same depths without the gate readout (cost of the gate itself = gate - gate-nohead);
  fixed2/3/4   every token that many loops (nothing to complete), same code path.
The prompt and the first --start tokens of the trace are prefilled with all loops (exact, nothing pending), then
--window tokens are timed; every variant is repeated --repeats times and the median kept. The first trace only warms up.

  python -m experiments.ouro_latency --model M --traces depths-gate-4096-0.jsonl --start 1200 --window 256 \
      --count 6 --min-length 1456 --out results/ouro-paper/latency-1.7k.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from experiments.ouro_exit import LOOPS, DeferCache


@torch.no_grad()
def replay(model, ids, tokens, depths, head):
    """Decode `tokens` after the prefix `ids` with the given depths. Returns seconds, serial loops, the number of
    token-loops run (completion included) and the number of forwards that carried completed tokens."""
    body, width = model.model, len(ids)
    cache = DeferCache(len(body.layers), width + len(tokens) + 1)
    position = torch.arange(width + len(tokens) + 1, device="cuda")[None]

    def step(loop, x, places):
        start, count = cache.length[loop], x.shape[1]
        mask = None
        if count > 1 and start:
            mask = torch.ones(count, start + count, dtype=torch.bool, device=x.device).tril(start)[None, None]
        rotary = body.rotary_emb(x, places)
        new = x
        for layer in body.layers:
            new = layer(new, attention_mask=mask, position_ids=places, past_key_value=cache, use_cache=True,
                        cache_position=None, position_embeddings=rotary, current_ut=loop)
        cache.length[loop] += count
        return body.norm(new)

    state = body.embed_tokens(ids[None])
    for loop in range(LOOPS):
        step(loop, state, position[:, :width])
    waiting = [None] * LOOPS
    forced = torch.tensor(tokens, device="cuda")[:, None, None]
    work = events = 0
    torch.cuda.synchronize()
    began = time.time()
    for t, d in enumerate(depths):
        x = body.embed_tokens(forced[t])
        stay = None
        for loop in range(d):
            batch = x if waiting[loop] is None else torch.cat([waiting[loop], x], 1)
            waiting[loop] = None
            start = cache.length[loop]
            new = step(loop, batch, position[:, start:start + batch.shape[1]])
            work += batch.shape[1]
            events += batch.shape[1] > 1
            if batch.shape[1] > 1 and loop + 1 < LOOPS:  # completed older tokens now wait for the next loop
                older = new[:, :-1]
                waiting[loop + 1] = older if waiting[loop + 1] is None else torch.cat([waiting[loop + 1], older], 1)
            x = new[:, -1:]
            if head and loop < LOOPS - 1:  # cumulative exit probability, as the gate rule reads it after loops 1-3
                g = 1 - torch.sigmoid(body.early_exit_gate(x).float())
                stay = g if stay is None else stay * g
                if loop >= 1:
                    _ = (1 - stay) < 0.2857
        if d < LOOPS:
            waiting[d] = x if waiting[d] is None else torch.cat([waiting[d], x], 1)
        model.lm_head(x).argmax(-1)  # the next token is forced, but its logits are paid for as in real decoding
    torch.cuda.synchronize()
    return time.time() - began, sum(depths), work, events


def completed(depths):
    """W of the window by the formula, as a check on the replay's own count (pending loops at the end excluded)."""
    w, top = 0, 0
    for d in reversed(depths):
        top = max(top, d)
        w += top
    return w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", help="unused; appended by zenith_ouro.sbatch")
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--start", type=int, default=1200, help="trace tokens prefilled before the timed window")
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--count", type=int, default=6, help="traces to time (plus one warm-up)")
    parser.add_argument("--min-length", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from experiments.ouro_tta import load

    model = load(args, torch.bfloat16)
    rows = [json.loads(line) for f in args.traces for line in f.read_text().splitlines()]
    rows = [r for r in rows if len(r["tokens"]) >= max(args.min_length, args.start + args.window)]
    seen, chosen = set(), []
    for r in rows:  # spread over benchmarks: one per benchmark in turn
        b = r["key"].rsplit("-", 1)[0]
        if b not in seen or len(seen) >= 5:
            chosen.append(r)
            seen.add(b)
        if len(chosen) == args.count + 1:
            break
    variants = {"gate": None, "gate-nohead": None, "fixed2": 2, "fixed3": 3, "fixed4": 4}
    results = []
    for number, r in enumerate(chosen):
        ids = torch.tensor(r["prompt"] + r["tokens"][:args.start], device="cuda")
        tokens = r["tokens"][args.start:args.start + args.window]
        own = r["depths"][args.start:args.start + args.window]
        row = {"key": r["key"], "trace length": len(r["tokens"]), "window depths": [own.count(k) for k in (2, 3, 4)],
               "W by formula": completed(own)}
        for name, fixed in variants.items():
            depths = own if fixed is None else [fixed] * len(own)
            runs = [replay(model, ids, tokens, depths, head=(name == "gate")) for _ in range(args.repeats)]
            seconds = statistics.median(r_[0] for r_ in runs)
            _, serial, work, events = runs[0]
            row[name] = {"seconds": seconds, "ms per token": 1000 * seconds / len(depths),
                         "S": serial, "completed token-loops": work - serial, "completion batches": events,
                         "ms per serial loop": 1000 * seconds / serial,
                         "spread": [min(r_[0] for r_ in runs), max(r_[0] for r_ in runs)]}
        if number == 0:
            continue  # warm-up
        g, f3 = row["gate"]["ms per serial loop"], row["fixed3"]["ms per serial loop"]
        row["kappa vs fixed3"] = g / f3
        row["kappa vs fixed2"] = g / row["fixed2"]["ms per serial loop"]
        row["kappa vs fixed4"] = g / row["fixed4"]["ms per serial loop"]
        row["gate readout share"] = 1 - row["gate-nohead"]["seconds"] / row["gate"]["seconds"]
        # latency model in units of one token-loop: fixed depth d costs e + l*d per token (fit on fixed 2/3/4);
        # whatever the gate trace costs beyond e*T + l*S is completion (gate-nohead) or readout (gate - gate-nohead)
        n = len(own)
        xs, ys = [2, 3, 4], [1000 * row[f"fixed{k}"]["seconds"] / n for k in (2, 3, 4)]
        l = (ys[2] - ys[0]) / 2
        e = statistics.mean(y - l * x for x, y in zip(xs, ys))
        base = e * n + l * row["gate"]["S"]
        nohead, full = 1000 * row["gate-nohead"]["seconds"], 1000 * row["gate"]["seconds"]
        row["ms per loop (fit)"], row["ms per token outside loops (fit)"] = l, e
        row["L/S (completion only)"] = 1 + (nohead - base) / (l * row["gate"]["S"])
        row["L/S (completion + readout)"] = 1 + (full - base) / (l * row["gate"]["S"])
        row["c: loops per completion batch"] = (nohead - base) / l / max(row["gate-nohead"]["completion batches"], 1)
        row["completion batches per token"] = row["gate-nohead"]["completion batches"] / n
        results.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if not isinstance(v, dict)}), flush=True)
    summary = {}
    for field in ("kappa vs fixed3", "kappa vs fixed2", "kappa vs fixed4", "gate readout share",
                  "L/S (completion only)", "L/S (completion + readout)", "c: loops per completion batch",
                  "completion batches per token", "ms per loop (fit)", "ms per token outside loops (fit)"):
        values = sorted(r[field] for r in results)
        summary[field] = {"median": statistics.median(values), "min": values[0], "max": values[-1]}
    for name in variants:
        summary[f"{name} ms per serial loop (median)"] = statistics.median(r[name]["ms per serial loop"] for r in results)
        summary[f"{name} ms per token (median)"] = statistics.median(r[name]["ms per token"] for r in results)
    meta = {"device": torch.cuda.get_device_name(0), "dtype": "bfloat16", "torch": torch.__version__,
            "start": args.start, "window": args.window, "repeats": args.repeats}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "summary": summary, "traces": results}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
