"""Time of one loop (all 24 shared layers) of Ouro-1.4B-Thinking on GH200: one decoding step versus one catch-up pass.

When per-token depth varies, a token that runs loop k needs the loop-k keys and values of every earlier position.
Those that are missing can be computed exactly in one parallel pass over the span of positions that lack them
(like a prefill), using the stored inputs of loop k. This measures what such a pass costs, in units of one
decoding step at the same context length, so that later results can convert passes into latency.

    python -m experiments.ouro_catchup_bench run --model ... --json results/ouro-catchup/bench.json

Same code path as our decoding (HF layers with sdpa, bf16, preallocated keys and values).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

LAYERS, HEADS, WIDTH = 24, 16, 128


class Cache:
    """Preallocated keys and values for one loop; update writes positions [start, start + new) and returns [0, end)."""

    def __init__(self, rows, capacity):
        shape = (rows, HEADS, capacity, WIDTH)
        self.keys = [torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for _ in range(LAYERS)]
        self.values = [torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for _ in range(LAYERS)]
        self.start = self.end = 0

    def update(self, keys, values, slot, _=None):
        layer = slot % LAYERS
        self.keys[layer][:, :, self.start:self.end] = keys
        self.values[layer][:, :, self.start:self.end] = values
        return self.keys[layer][:, :, :self.end], self.values[layer][:, :, :self.end]


@torch.no_grad()
def one_loop(model, state, cache, context, span, loop=2):
    """One pass of the 24 layers over the last `span` positions of a `context`-long sequence."""
    body = model.model
    rows = state.shape[0]
    position = torch.arange(context - span, context, device="cuda")[None].expand(rows, -1)
    rotary = body.rotary_emb(state, position)
    cache.start, cache.end = context - span, context
    if span == 1:
        mask = None
    else:
        keys = torch.arange(context, device="cuda")
        mask = (keys[None] <= position[0][:, None])[None, None].expand(rows, 1, span, context)
    for layer in body.layers:
        state = layer(state, attention_mask=mask, position_ids=position, past_key_value=cache, use_cache=True,
                      cache_position=None, position_embeddings=rotary, current_ut=loop)
    return body.norm(state)


def timed(fn, repeats):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) / repeats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, help="unused, for the shared sbatch script")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32], help="sequences decoded together")
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--spans", type=int, nargs="+", default=[1, 8, 32, 128, 512, 1024, 2048, 4096])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    from experiments.ouro_tta import load

    model = load(argparse.Namespace(model=args.model), torch.bfloat16)
    print(torch.cuda.get_device_name(), flush=True)
    out = []
    for rows in args.rows:
        cache = Cache(rows, max(args.contexts))
        for context in args.contexts:
            base = None
            for span in [s for s in args.spans if s <= context]:
                if rows * span * context > 32 * 4096 * 1024:  # the span mask alone would be too large
                    continue
                state = torch.randn(rows, span, 2048, dtype=torch.bfloat16, device="cuda")
                ms = timed(lambda: one_loop(model, state, cache, context, span), args.repeats)
                base = ms if span == 1 else base
                row = {"rows": rows, "context": context, "span": span, "ms": ms, "decode steps": ms / base}
                out.append(row)
                print(f"rows {rows:3d} context {context:5d} span {span:5d}: {ms:7.2f} ms = {ms / base:6.2f} decoding steps",
                      flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
